"""Testa o servidor de renderização (local ou no pod do RunPod): GET /health e
POST /render com uma imagem de entrada. Só usa a biblioteca padrão do Python --
não precisa da venv do projeto, roda em qualquer máquina com Python 3.10+.

Uso:
    python scripts/test_render.py caminho/imagem.jpg \
        --url https://<pod-id>-8000.proxy.runpod.net \
        --api-key <mesmo valor do API_KEY do servidor> \
        --prompt "mesma sala, de dia, com iluminação natural"

--url e --api-key também podem vir das variáveis de ambiente RENDER_URL e API_KEY.
"""

import argparse
import base64
import json
import mimetypes
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


# O proxy do RunPod fica atrás do Cloudflare, que bloqueia (HTTP 403 / erro 1010) o
# User-Agent padrão do urllib por parecer bot -- manda um de navegador normal.
_BROWSER_HEADERS = {
    'User-Agent': (
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
        '(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    )
}


_IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.webp'}


def _get_json(url: str, timeout: float, api_key: str | None = None) -> dict:
    # No RunPod Serverless o gateway exige a chave do RunPod até nos GETs (/health, /ping).
    headers = {**_BROWSER_HEADERS, **({'Authorization': f'Bearer {api_key}'} if api_key else {})}
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode('utf-8', 'replace')
        raise SystemExit(f'Erro HTTP {exc.code} em {url}: {detail}')
    except urllib.error.URLError as exc:
        raise SystemExit(f'Falha ao conectar em {url}: {exc.reason}')


def _post_json(url: str, headers: dict, body: bytes, timeout: float) -> dict:
    req = urllib.request.Request(url, data=body, method='POST', headers={**_BROWSER_HEADERS, **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode('utf-8', 'replace')
        raise SystemExit(f'Erro HTTP {exc.code} em {url}: {detail}')
    except urllib.error.URLError as exc:
        raise SystemExit(f'Falha ao conectar em {url}: {exc.reason}')


def check_health(base_url: str, api_key: str | None = None) -> None:
    print('== GET /health')
    data = _get_json(f'{base_url}/health', timeout=15.0, api_key=api_key)
    print(json.dumps(data, indent=2, ensure_ascii=False))
    if data.get('status') != 'ready':
        raise SystemExit(f"Servidor não está pronto (status={data.get('status')!r}).")


def _to_data_uri(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or 'image/jpeg'
    image_b64 = base64.b64encode(path.read_bytes()).decode('ascii')
    return f'data:{mime};base64,{image_b64}'


def render(
    base_url: str,
    api_key: str | None,
    image_path: Path,
    prompt: str,
    scene_type: str,
    output_format: str,
    upscaler: str | None = None,
    seed: int | None = None,
    negative_prompt: str | None = None,
    prompt_mode: str | None = None,
    ref_paths: list[Path] | None = None,
    extra_prompt: str | None = None,
) -> dict:
    refs = ref_paths or []
    ref_label = f' + {len(refs)} ref ({", ".join(p.name for p in refs)})' if refs else ''
    print(f'== POST /render ({image_path.name}{ref_label})')
    body: dict = {
        'image': _to_data_uri(image_path),
        'prompt': prompt,
        'sceneType': scene_type,
        'outputFormat': output_format,
    }
    if refs:
        body['referenceImages'] = [_to_data_uri(p) for p in refs]
    if extra_prompt:
        body['extraPrompt'] = extra_prompt
    if upscaler:
        body['upscaler'] = upscaler  # sobrescreve o UPSCALER do servidor (comparações)
    if seed is not None:
        body['seed'] = seed  # mesma seed = mesmo render (comparações justas)
    if negative_prompt is not None:
        body['negativePrompt'] = negative_prompt  # ignorado com Lightning (sem CFG)
    if prompt_mode:
        body['promptMode'] = prompt_mode  # request = usa o --prompt mesmo com servidor em strict
    payload = json.dumps(body).encode('utf-8')

    headers = {'Content-Type': 'application/json'}
    if api_key:
        headers['Authorization'] = f'Bearer {api_key}'

    t0 = time.monotonic()
    data = _post_json(f'{base_url}/render', headers, payload, timeout=180.0)
    wall_s = time.monotonic() - t0
    print(f"Resposta em {wall_s:.1f}s (servidor reportou {data['elapsed_ms']} ms), modelo: {data['model']}")
    return data


def save_result(image_field: str, out_path: Path) -> None:
    if image_field.startswith('data:'):
        _, b64_data = image_field.split(',', 1)
        out_path.write_bytes(base64.b64decode(b64_data))
        print(f'Salvo em {out_path}')
        return

    print(f'Resultado é uma URL (RETURN_MODE != base64): {image_field}')
    try:
        req = urllib.request.Request(image_field, headers=_BROWSER_HEADERS)
        with urllib.request.urlopen(req, timeout=60) as resp:
            out_path.write_bytes(resp.read())
        print(f'Baixado e salvo em {out_path}')
    except Exception as exc:
        print(f'Não consegui baixar automaticamente ({exc}); abra a URL manualmente.')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        'image', type=Path,
        help='Imagem de entrada, ou uma pasta (renderiza todas as imagens dela, uma por vez)',
    )
    parser.add_argument('--url', default=None, help='Base URL do servidor (ou env RENDER_URL)')
    parser.add_argument('--api-key', default=None, help='API key (ou env API_KEY)')
    parser.add_argument(
        '--prompt',
        default='Render fotorrealista da mesma cena, iluminação natural de dia',
        help='Prompt de geração',
    )
    parser.add_argument('--scene-type', default='interior', help='sceneType enviado na requisição')
    parser.add_argument('--output-format', default='jpg', choices=['jpg', 'jpeg', 'png', 'webp'])
    parser.add_argument(
        '--out', type=Path, default=None,
        help='Onde salvar (default: <imagem>_render.<ext>; com pasta: <pasta>/renders/)',
    )
    parser.add_argument(
        '--upscaler', default=None,
        help='Sobrescreve o upscaler do servidor (none, realesrgan_x2, realesrgan_x4, swinir_x4)',
    )
    parser.add_argument('--seed', type=int, default=None, help='Semente fixa (render reproduzível)')
    parser.add_argument(
        '--negative-prompt', default=None,
        help='Prompt negativo (sobrescreve o NEGATIVE_PROMPT do servidor; sem efeito com Lightning)',
    )
    parser.add_argument(
        '--prompt-mode', default=None, choices=['request', 'strict', 'strict_plus'],
        help='Sobrescreve o PROMPT_MODE do servidor (request = usa o --prompt)',
    )
    parser.add_argument(
        '--extra-prompt', default=None,
        help='Texto adicional anexado depois do prompt padrão do servidor (inclusive em strict)',
    )
    parser.add_argument(
        '--ref', action='append', type=Path, default=[], dest='refs',
        help='Imagem de referência extra (pode repetir até 4x; vira image 2, image 3... no prompt)',
    )
    parser.add_argument('--skip-health', action='store_true', help='Pula a checagem de /health antes de renderizar')
    args = parser.parse_args()

    base_url = (args.url or os.environ.get('RENDER_URL') or '').rstrip('/')
    if not base_url:
        parser.error('Informe --url ou defina a variável de ambiente RENDER_URL')
    api_key = args.api_key or os.environ.get('API_KEY')

    if not args.image.exists():
        parser.error(f'Imagem ou pasta não encontrada: {args.image}')
    for ref_path in args.refs:
        if not ref_path.is_file():
            parser.error(f'Imagem de referência não encontrada: {ref_path}')

    if not args.skip_health:
        check_health(base_url, api_key)

    if args.image.is_file():
        result = render(
            base_url, api_key, args.image, args.prompt, args.scene_type, args.output_format,
            args.upscaler, args.seed, args.negative_prompt, args.prompt_mode, args.refs,
            args.extra_prompt,
        )
        out_path = args.out or args.image.with_name(f'{args.image.stem}_render.{args.output_format}')
        save_result(result['image'], out_path)
        return

    # Pasta: uma requisição por vez (o servidor processa uma imagem por vez e o proxy do
    # RunPod corta requisições que esperam mais de ~100 s na fila).
    images = sorted(p for p in args.image.iterdir() if p.suffix.lower() in _IMAGE_EXTS)
    if not images:
        parser.error(f'Nenhuma imagem em {args.image}')
    out_dir = args.out or args.image / 'renders'
    out_dir.mkdir(parents=True, exist_ok=True)
    falhas = []
    for i, path in enumerate(images, 1):
        print(f'[{i}/{len(images)}]')
        try:
            result = render(
                base_url, api_key, path, args.prompt, args.scene_type, args.output_format,
                args.upscaler, args.seed, args.negative_prompt, args.prompt_mode, args.refs,
                args.extra_prompt,
            )
            save_result(result['image'], out_dir / f'{path.stem}.{args.output_format}')
        except SystemExit as exc:  # erros HTTP/conexão de uma imagem não param o lote
            print(f'Falhou: {exc}')
            falhas.append(path.name)
    print(f'Pronto: {len(images) - len(falhas)} de {len(images)} em {out_dir}')
    if falhas:
        print('Falharam: ' + ', '.join(falhas))


if __name__ == '__main__':
    main()
