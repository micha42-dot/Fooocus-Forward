import os
import re
import shutil
import tempfile
import uuid
from contextlib import contextmanager
import args_manager
import modules.config
import json
from html import escape
import urllib.parse

from PIL import Image
from PIL.PngImagePlugin import PngInfo
from filelock import FileLock
from modules.flags import OutputFormat
from modules.meta_parser import MetadataParser, get_exif
from modules.util import generate_temp_filename


_HISTORY_MAX_ENTRIES = 250
_HISTORY_MAX_BYTES = 1024 * 1024
_HISTORY_SPLIT = b'<!--fooocus-log-split-->'
_OLDER_LINK = re.compile(rb'<a href="(log-[0-9a-f]{32}\.html)">Older</a>')


@contextmanager
def _new_image_file(folder, extension):
    date, target, name = generate_temp_filename(folder=folder, extension=extension)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    stem, suffix = os.path.splitext(target)
    attempt = 0
    while True:
        try:
            stream = open(target, 'xb')
            break
        except FileExistsError:
            attempt += 1
            target = f'{stem}_{attempt}{suffix}'
            name = os.path.basename(target)
    try:
        with stream:
            yield date, target, name, stream
    except BaseException:
        os.unlink(target)
        raise


def get_current_html_path(output_format=None):
    output_format = output_format if output_format else modules.config.default_output_format
    date_string, local_temp_filename, only_name = generate_temp_filename(folder=modules.config.path_outputs,
                                                                         extension=output_format)
    html_name = os.path.join(os.path.dirname(local_temp_filename), 'log.html')
    return html_name


def log(img, metadata, metadata_parser: MetadataParser | None = None, output_format=None, task=None, persist_image=True) -> str:
    path_outputs = modules.config.temp_path if args_manager.args.disable_image_log or not persist_image else modules.config.path_outputs
    output_format = output_format if output_format else modules.config.default_output_format
    parsed_parameters = metadata_parser.to_string(metadata.copy()) if metadata_parser is not None else ''
    image = Image.fromarray(img)
    # PNG compression changes storage and CPU time only. Keep enough compression
    # for permanent images and Enhance results that may later be promoted.
    options = {'compress_level': 2} if output_format == OutputFormat.PNG.value else {}
    if output_format == OutputFormat.PNG.value and parsed_parameters:
        pnginfo = PngInfo()
        pnginfo.add_text('parameters', parsed_parameters)
        pnginfo.add_text('fooocus_scheme', metadata_parser.get_scheme().value)
        options['pnginfo'] = pnginfo
    elif output_format == OutputFormat.JPEG.value:
        options.update(quality=95, optimize=True, progressive=True)
    elif output_format == OutputFormat.WEBP.value:
        options.update(quality=95, lossless=False)
    if output_format in (OutputFormat.JPEG.value, OutputFormat.WEBP.value):
        options['exif'] = get_exif(parsed_parameters, metadata_parser.get_scheme().value) if metadata_parser else Image.Exif()

    with _new_image_file(path_outputs, output_format) as (date_string, local_temp_filename, only_name, stream):
        image.save(stream, **options)

    # A temporary Enhance image is logged once if promoted to a final result.
    if args_manager.args.disable_image_log or not persist_image:
        return local_temp_filename

    return _record_saved_image(date_string, local_temp_filename, only_name, metadata, task)


def persist_image_copy(source, output_format, metadata, task):
    with open(source, 'rb') as original:
        with _new_image_file(modules.config.path_outputs, output_format) as (date, target, name, destination):
            shutil.copyfileobj(original, destination)
    return _record_saved_image(date, target, name, metadata, task)


def _record_saved_image(date, path, name, metadata, task):
    # The image has already been closed successfully. A busy or unreadable
    # history file must not discard this result or stop the remaining batch.
    try:
        write_history(date, path, name, metadata, task)
    except (OSError, UnicodeError) as exc:
        print(f'[History] Saved {path}, but could not update log.html: {exc}')
    return path


def _history_tail(path, entry_size):
    """Read only the live page. None means preserve it intact as an older page."""
    try:
        with open(path, 'rb') as previous:
            size = os.fstat(previous.fileno()).st_size
            if size and size + entry_size > _HISTORY_MAX_BYTES:
                return None
            page = previous.read(size)
    except FileNotFoundError:
        return b'', None
    if page.count(b'class="image-container"') + page.count(b"class='image-container'") >= _HISTORY_MAX_ENTRIES:
        return None
    parts = page.split(_HISTORY_SPLIT, 2)
    if len(parts) == 3 and _HISTORY_SPLIT not in parts[2]:
        older = _OLDER_LINK.search(parts[0])
        return parts[1], older[1] if older else None
    # Keep old entry fragments inline. Never nest or truncate an unrecognized
    # HTML document or partially written split log.
    if len(parts) != 1 or b'<html' in page[:1024].lower():
        return None
    return page, None


def _replace_page(path, mode_source, chunks):
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(dir=os.path.dirname(path), prefix='.log-',
                                         suffix='.tmp', delete=False) as output:
            temp_name = output.name
            output.writelines(chunks)
        if os.path.isfile(mode_source):
            shutil.copymode(mode_source, temp_name)
        os.replace(temp_name, path)
    finally:
        if temp_name is not None and os.path.exists(temp_name):
            os.unlink(temp_name)


def _archive_page(path):
    # The live file is always replaced, never modified in place. A hard link
    # snapshots even a very large legacy day without copying it. Other volumes
    # (e.g. exFAT) use a bounded, atomic copy. Neither path scans the directory.
    archive = os.path.join(os.path.dirname(path), f'log-{uuid.uuid4().hex}.html')
    try:
        os.link(path, archive)
    except FileExistsError:
        raise
    except OSError:
        with open(path, 'rb') as previous:
            _replace_page(archive, path, iter(lambda: previous.read(1024 * 1024), b''))
    return archive


def write_history(date_string, local_temp_filename, only_name, metadata, task):
    html_name = os.path.join(os.path.dirname(local_temp_filename), 'log.html')

    css_styles = (
        "<style>"
        "body { background-color: #121212; color: #E0E0E0; } "
        "a { color: #BB86FC; } "
        ".metadata { border-collapse: collapse; width: 100%; } "
        ".metadata .label { width: 15%; } "
        ".metadata .value { width: 85%; font-weight: bold; } "
        ".metadata th, .metadata td { border: 1px solid #4d4d4d; padding: 4px; } "
        ".image-container img { height: auto; max-width: 512px; display: block; padding-right:10px; } "
        ".image-container div { text-align: center; padding: 4px; } "
        "hr { border-color: gray; } "
        "button { background-color: black; color: white; border: 1px solid grey; border-radius: 5px; padding: 5px 10px; text-align: center; display: inline-block; font-size: 16px; cursor: pointer; }"
        "button:hover {background-color: grey; color: black;}"
        "</style>"
    )

    js = (
        """<script>
        function to_clipboard(txt) { 
        txt = decodeURIComponent(txt);
        if (navigator.clipboard && navigator.permissions) {
            navigator.clipboard.writeText(txt)
        } else {
            const textArea = document.createElement('textArea')
            textArea.value = txt
            textArea.style.width = 0
            textArea.style.position = 'fixed'
            textArea.style.left = '-999px'
            textArea.style.top = '10px'
            textArea.setAttribute('readonly', 'readonly')
            document.body.appendChild(textArea)

            textArea.select()
            document.execCommand('copy')
            document.body.removeChild(textArea)
        }
        alert('Copied to Clipboard!\\nPaste to prompt area to load parameters.\\nCurrent clipboard content is:\\n\\n' + txt);
        }
        </script>"""
    )

    begin_part = f"<!DOCTYPE html><html><head><title>Fooocus Log {date_string}</title>{css_styles}</head><body>{js}<p>Fooocus Log {date_string} (private)</p>\n<p>Metadata is embedded if enabled in the config or developer debug mode. You can find the information for each image in line Metadata Scheme.</p>\n"

    div_name = only_name.replace('.', '_')
    item = f"<div id=\"{div_name}\" class=\"image-container\"><hr><table><tr>\n"
    item += f"<td><a href=\"{only_name}\" target=\"_blank\"><img src='{only_name}' onerror=\"this.closest('.image-container').style.display='none';\" loading='lazy'/></a><div>{only_name}</div></td>"
    item += "<td><table class='metadata'>"
    for label, key, value in metadata:
        value_txt = escape(str(value)).replace('\n', '<br>')
        item += f"<tr><td class='label'>{escape(str(label))}</td><td class='value'>{value_txt}</td></tr>\n"

    if task is not None and 'positive' in task and 'negative' in task:
        full_prompt_details = f"""<details><summary>Positive</summary>{escape(', '.join(task['positive']))}</details>
        <details><summary>Negative</summary>{escape(', '.join(task['negative']))}</details>"""
        item += f"<tr><td class='label'>Full raw prompt</td><td class='value'>{full_prompt_details}</td></tr>\n"

    item += "</table>"

    js_txt = urllib.parse.quote(json.dumps({k: v for _, k, v, in metadata}, indent=0), safe='')
    item += f"</br><button onclick=\"to_clipboard('{js_txt}')\">Copy to Clipboard</button>"

    item += "</td>"
    item += "</tr></table></div>\n\n"

    header, entry = begin_part.encode('utf-8'), item.encode('utf-8')
    with FileLock(html_name + '.lock', timeout=5):
        tail = _history_tail(html_name, len(entry))
        archive = _archive_page(html_name) if tail is None else None
        try:
            middle, older = tail if tail is not None else (b'', os.path.basename(archive).encode('ascii'))
            navigation = b'<nav aria-label="History"><a href="log.html">Latest</a>'
            if older:
                navigation += b' | <a href="' + older + b'">Older</a>'
            source = html_name if os.path.isfile(html_name) else local_temp_filename
            _replace_page(html_name, source, (header, navigation, b'</nav>\n', _HISTORY_SPLIT, entry,
                                              middle, _HISTORY_SPLIT, b'</body></html>'))
        except Exception:
            # Publication failed. The original log is still current, so the
            # private snapshot from this attempt has no incoming links.
            if archive is not None:
                os.unlink(archive)
            raise
    print(f'Image generated with private log at: {html_name}')

    return local_temp_filename
