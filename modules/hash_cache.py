import json
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from threading import RLock

from modules.model_paths import get_file_from_folder_list
from modules.model_signature import cached_digest, file_signature, sha256, HASH_SHA256_LENGTH

hash_cache_filename = 'hash_cache.txt'
hash_cache = {}
_cache_lock = RLock()


def sha256_from_cache(filepath):
    filepath = os.path.realpath(filepath)
    # Hash large models outside the lock so rebuild workers can run concurrently.
    for _ in range(2):
        signature = file_signature(filepath)
        with _cache_lock:
            cached = hash_cache.get(filepath)
            if cached and cached['signature'] == signature:
                return cached['sha256']

        digest = cached_digest(filepath, signature)
        if digest:
            hash_value = digest[:HASH_SHA256_LENGTH]
        else:
            print(f"[Cache] Calculating sha256 for {filepath}")
            hash_value = sha256(filepath)
        with _cache_lock:
            if file_signature(filepath) != signature:
                continue
            hash_cache[filepath] = {'sha256': hash_value, 'signature': signature}
            save_cache_to_file(filepath)
            return hash_value
    raise OSError(f'Model changed while hashing: {filepath}')


def load_cache_from_file(*, validate=False):
    """Load the index without opening model files. Every lookup checks its live signature."""
    try:
        with _cache_lock, open(hash_cache_filename, 'rb') as fp:
            for line in fp:
                try:
                    entry = json.loads(line)
                except (ValueError, RecursionError):
                    continue
                if not isinstance(entry, dict):
                    continue
                for filepath, record in entry.items():
                    # Legacy path-only hashes have no file identity. Recompute on demand.
                    if not isinstance(record, dict):
                        continue
                    digest = record.get('sha256')
                    if not isinstance(digest, str) or not re.fullmatch(rf'[0-9a-fA-F]{{{HASH_SHA256_LENGTH}}}', digest):
                        continue
                    fields = record.get('signature')
                    if not (isinstance(fields, list) and len(fields) == 5 and all(type(v) is int for v in fields)):
                        continue
                    signature = tuple(fields)
                    if validate:
                        try:
                            if signature != file_signature(filepath):
                                continue
                        except (OSError, ValueError):
                            continue
                    hash_cache[filepath] = {'sha256': digest.lower(), 'signature': signature}
    except FileNotFoundError:
        pass
    except OSError as e:
        print(f'[Cache] Loading failed: {e}')


def save_cache_to_file(filename=None):
    temp_name = None
    try:
        with _cache_lock:
            if filename is not None:
                with open(hash_cache_filename, 'at', encoding='utf-8') as fp:
                    fp.write(json.dumps({filename: hash_cache[filename]}) + '\n')
                return
            with tempfile.NamedTemporaryFile('w', dir=os.path.dirname(os.path.abspath(hash_cache_filename)),
                                             encoding='utf-8', delete=False) as fp:
                temp_name = fp.name
                for path, record in sorted(hash_cache.items()):
                    fp.write(json.dumps({path: record}) + '\n')
            os.replace(temp_name, hash_cache_filename)
            temp_name = None
    except OSError as e:
        print(f'[Cache] Saving failed: {e}')
    finally:
        if temp_name is not None:
            os.unlink(temp_name)


def init_cache(model_filenames, paths_checkpoints, lora_filenames, paths_loras):
    import args_manager

    rebuild = args_manager.args.rebuild_hash_cache
    load_cache_from_file(validate=bool(rebuild))
    if rebuild:
        rebuild_cache(lora_filenames, model_filenames, paths_checkpoints, paths_loras,
                      max_workers=rebuild if rebuild > 0 else None)
        save_cache_to_file()


def rebuild_cache(lora_filenames, model_filenames, paths_checkpoints, paths_loras, max_workers=None):
    def thread(filename, paths):
        filepath = get_file_from_folder_list(filename, paths)
        try:
            sha256_from_cache(filepath)
        except OSError as error:
            print(f'[Cache] Skipping {filepath}: {error}')

    print('[Cache] Rebuilding hash cache')
    with ThreadPoolExecutor(max_workers=max_workers or os.cpu_count() or 1) as executor:
        for model_filename in model_filenames:
            executor.submit(thread, model_filename, paths_checkpoints)
        for lora_filename in lora_filenames:
            executor.submit(thread, lora_filename, paths_loras)
    print('[Cache] Done')
