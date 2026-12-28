"""Ollama pinned Go-template rendering, native GGUF tokenization, and wall-bounded generation."""
import json
import re
import subprocess
import sys
import time
import urllib.request
from .common import api, digest, read, HERE, ROOT

URL = 'http://127.0.0.1:11434'
DEFAULT_PLAN_DATE = '2026-11-25'


def snapshot(model):
    tags = api(URL + '/api/tags')['models']
    entry = next((x for x in tags if x['name'] == model['tag']), None)
    if entry is None or entry['digest'] != model['digest']:
        raise RuntimeError('Model missing or digest changed: ' + model['id'])
    show = api(URL + '/api/show', {'model': model['tag']})
    lengths = [v for k, v in show['model_info'].items() if k.endswith('.context_length')]
    if len(lengths) != 1 or not isinstance(lengths[0], int):
        raise RuntimeError('Ambiguous native context')
    return {'model_digest': entry['digest'], 'template_sha256': digest(show['template']),
            'show': show, 'native_context': lengths[0], 'runtime_version': api(URL + '/api/version')['version']}


class Runtime:
    def __init__(self, model, context=None):
        self.model = model
        self.thinking = "low" if model["id"] == "gptoss_20b" else (True if model["id"] == "lfm25_26b" else False)
        self.identity = snapshot(model)
        self.context = context or min(8192, self.identity['native_context'])
        if self.context > self.identity['native_context']:
            raise ValueError('Requested context exceeds native context')
        self.runner = None
        self.rendered_prompts = {}

    def unload(self):
        for m in api(URL + '/api/ps')['models']:
            api(URL + '/api/generate', {'model': m['name'], 'keep_alive': 0, 'stream': False}, timeout=60)
        for _ in range(50):
            if not api(URL + '/api/ps')['models']:
                return
            time.sleep(.1)
        raise RuntimeError('Could not isolate residency')

    def load(self):
        self.unload()
        started = time.monotonic()
        api(URL + '/api/generate', {'model': self.model['tag'], 'stream': False, 'keep_alive': '30m',
                                    'shift': False, 'truncate': False, 'options': {'num_ctx': self.context}}, timeout=180)
        self.load_seconds = time.monotonic() - started
        # Bind to the actual process for the weight blob returned by Ollama, not an arbitrary port.
        blob = re.search(r'^FROM\s+(.+)$', self.identity['show']['modelfile'], re.M)
        if not blob:
            raise RuntimeError('No model source in Modelfile')
        listing = subprocess.check_output(['ps', '-Ao', 'pid=,command='], text=True)
        sources = {blob.group(1).strip(), self.model['tag']}
        matches = [line for line in listing.splitlines()
                   if '--port ' in line and any('--model ' + source in line for source in sources)
                   and ('llama-server' in line or 'ollama runner' in line)]
        if len(matches) != 1:
            raise RuntimeError('Native runner discovery ambiguous/unsupported')
        port = re.search(r'--port\s+(\d+)', matches[0])
        if not port:
            raise RuntimeError('Native runner has no port')
        self.runner = f'http://127.0.0.1:{port.group(1)}'
        self.runner_command = matches[0].strip()
        self.render('Reply with OK.')  # Capability check, no text generation.

    def render(self, prompt):
        # The runner /apply-template may silently use generic ChatML (e.g. gpt-oss).
        # Render the installed Ollama template through Ollama's own Go engine.
        plan_path = HERE / 'plan.json'
        plan_date = read(plan_path)['date'] if plan_path.exists() else DEFAULT_PLAN_DATE
        _ = self.identity['show']['template'].replace('{{ currentDate }}', plan_date)
        response = api(URL + '/api/generate', {
            'model': self.model['tag'], 'prompt': prompt, 'think': self.thinking,
            '_debug_render_only': True, 'stream': False, 'keep_alive': '30m',
            'shift': False, 'truncate': False, 'options': {'num_ctx': self.context},
        })
        rendered = response['_debug_info']['rendered_template']
        self.rendered_prompts[rendered] = prompt
        return rendered

    def tokenize(self, text):
        return api(self.runner + '/tokenize', {
            'content': text, 'add_special': not text.startswith(('<bos>', '<|startoftext|>')), 'parse_special': True,
        })['tokens']

    def detokenize(self, tokens):
        return api(self.runner + '/detokenize', {'tokens': tokens})['content']

    def fit(self, render_prompt, context_text, cap):
        """Return rendered prompt, token count and removed document characters."""
        original = render_prompt(context_text)
        rendered = self.render(original)
        n = len(self.tokenize(rendered))
        self.original_prompt_tokens = n
        self.original_prompt_sha256 = digest(rendered)
        budget = self.context - cap - 32
        if n <= budget:
            return rendered, n, 0
        if context_text is None:
            return None, n, 0
        low, high = 0, len(context_text)
        best = None
        while low <= high:
            keep = (low + high) // 2
            left = (keep + 1) // 2
            right = keep // 2
            crop = context_text[:left] + (context_text[-right:] if right else '')
            text = self.render(render_prompt(crop))
            count = len(self.tokenize(text))
            if count <= budget:
                best = (text, count, len(context_text) - keep)
                low = keep + 1
            else:
                high = keep - 1
        return best or (None, n, len(context_text))

    def generate(self, rendered, cap, stop=None):
        before = api(URL + '/api/ps')
        from .telemetry import ProcessTreeSampler
        sampler = ProcessTreeSampler(URL, .2).start()
        request = {
            'model': self.model['tag'], 'prompt': rendered,
            'template': '{{ range .Messages }}{{ if eq .Role "user" }}{{ .Content }}{{ end }}{{ end }}',
            'stream': True, 'think': self.thinking, 'shift': False, 'truncate': False,
            'keep_alive': '30m', 'options': {'temperature': 0, 'seed': 42, 'num_ctx': self.context, 'num_predict': cap},
        }
        if self.model['id'] in ('gemma4_e4b', 'gemma4_26b_a4b', 'lfm25_26b', 'lfm2_8b_a1b', 'lfm3_1_7b'):
            request['prompt'] = self.rendered_prompts[rendered]
            del request['template']
        if stop:
            request['options']['stop'] = stop
        started = time.monotonic()
        try:
            proc = subprocess.run(
                [sys.executable, '-m', 'rq1.runtime', '--worker'],
                input=json.dumps(request), capture_output=True, text=True, timeout=600, cwd=HERE,
            )
            if proc.returncode:
                raise RuntimeError(proc.stderr[-2000:])
            result = json.loads(proc.stdout)
        except subprocess.TimeoutExpired:
            result = {'raw_response': '', 'reasoning_if_exposed': '', 'error': 'RequestWallTimeout: 600 seconds',
                      'generation_status': 'backend_error', 'latency_seconds': time.monotonic() - started,
                      'ttft_seconds': None, 'terminal': {}}
            self.unload()
        except Exception as exc:
            result = {'raw_response': '', 'reasoning_if_exposed': '', 'error': f'{type(exc).__name__}: {exc}',
                      'generation_status': 'backend_error', 'latency_seconds': time.monotonic() - started,
                      'ttft_seconds': None, 'terminal': {}}
        finally:
            memory = sampler.stop()
        result['telemetry'] = {'process_memory': memory, 'running_before': before, 'running_after': api(URL + '/api/ps')}
        return result


def _run_stream_worker() -> None:
    """One HTTP stream per subprocess, allowing the parent to enforce a wall deadline."""
    request = json.load(sys.stdin)
    started = time.monotonic()
    text, thinking, first, terminal, error = [], [], None, {}, None
    try:
        req = urllib.request.Request(
            URL + '/api/generate',
            data=json.dumps(request).encode(),
            headers={'Content-Type': 'application/json'},
        )
        with urllib.request.urlopen(req, timeout=600) as stream:
            for line in stream:
                frame = json.loads(line)
                if frame.get('error'):
                    raise RuntimeError(frame['error'])
                fragment = frame.get('response', '')
                thought = frame.get('thinking', '')
                if fragment:
                    if first is None:
                        first = time.monotonic() - started
                    text.append(fragment)
                if thought:
                    thinking.append(thought)
                if frame.get('done'):
                    terminal = frame
                    break
            if not terminal:
                raise RuntimeError('Stream ended without done frame')
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    print(json.dumps({
        'raw_response': ''.join(text),
        'reasoning_if_exposed': ''.join(thinking),
        'generation_status': 'backend_error' if error else 'ok',
        'error': error,
        'latency_seconds': time.monotonic() - started,
        'ttft_seconds': first,
        'terminal': terminal,
    }))


if __name__ == '__main__':
    if '--worker' in sys.argv[1:]:
        _run_stream_worker()
