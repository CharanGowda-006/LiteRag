"""Download and verify the CC BY 4.0 MTL-QA release."""
import hashlib
import urllib.request
from pathlib import Path

HASHES={"train.csv":"d46c51b2ebef3b0c4984d42a59e92918",
        "dev.csv":"2e49454ea6021b891fc33b15ea5784e6",
        "test.csv":"3be07e089c6da0e73d25e582e0ed56a0",
        "kb.txt":"9f864bcfd71082b112c9370e4a1506a1"}
def main():
    p=Path("data/mtlqa")
    p.mkdir(parents=True,exist_ok=True)
    for name,expected in HASHES.items():
        dest=p/name
        if not dest.exists() or hashlib.md5(dest.read_bytes()).hexdigest()!=expected:
            url=f"https://zenodo.org/records/7456300/files/{name}?download=1"
            with urllib.request.urlopen(url,timeout=120) as response:
                content=response.read()
            if hashlib.md5(content).hexdigest()!=expected:
                raise ValueError(f"Checksum mismatch for {name}")
            dest.write_bytes(content)
        print(name,"verified")
if __name__=="__main__":
    main()
