import json
from concurrent.futures import ThreadPoolExecutor

import requests
def fetch_sizes(urls):
    if not urls:
        return 0
    sample = [urls[0], urls[len(urls) // 2]] if len(urls) > 8 else urls
    sizes = []

    def fetch_size(url):
        target = url[0] if isinstance(url, tuple) else url
        req = requests.get(target, stream=True, timeout=15)
        try:
            sizes.append(int(req.headers.get("Content-Length") or 0))
        finally:
            close_fn = getattr(req, "close", None)
            if callable(close_fn):
                close_fn()

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(fetch_size, sample))

    total = sum(sizes)
    if len(sample) < len(urls):
        return int(total * (len(urls) / len(sample)))
    return total

def file_read(file):
    with open(file) as file:
        if file.name.endswith('.json'):
            content = json.load(file)
        else:
            content = file.readlines()
            content = [i.strip('\n') for i in content]

        file.close()
    return content
