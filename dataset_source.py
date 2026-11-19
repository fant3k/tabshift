"""Download one archive of the EMBER2024 feature release into a disposable private cache."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download

REVISION = "3d23efef7c0f0b702c5024400cfff4c3744a3832"


@contextmanager
def feature_archive(filename):
    cache = Path.home() / "tabshift-cache"
    cache.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=cache) as private_cache:
        yield hf_hub_download(repo_id="joyce8/EMBER2024", filename=filename, repo_type="dataset",
                              revision=REVISION, cache_dir=private_cache)
