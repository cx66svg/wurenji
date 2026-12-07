"""Pin and verify the public model files required by the offline image."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import urlopen


MODELS = {
    "dinov2": (
        "facebook/dinov2-small", "ed25f3a31f01632728cabb09d1542f84ab7b0056",
        88_249_960, "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
    ),
    "dinov2-large": (
        "facebook/dinov2-large", "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
        1_217_522_888, "399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23",
    ),
    "efficientloftr": (
        "zju-community/efficientloftr", "face1a79050ffa3e9da28720d1cf93aaf2e8f421",
        64_263_488, "00a5edc343fa222eba763643553548ad37a05aa3d00d266553c9f6cf67bb0e64",
    ),
}
LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0.txt"
LICENSE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
METADATA_SHA256 = {
    "dinov2": {
        "README.md": "4c20dca454a8e5c670e8de5c7e6040f512aeca5438516f7623eedc4e3b00599c",
        "config.json": "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d",
        "preprocessor_config.json": "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
    },
    "dinov2-large": {
        "README.md": "0be39948cdb4f4c364c505c039cffe26ba8097b7300bf55f361952c8b17a5fee",
        "config.json": "12df51c069a2dc1305e34ba71ef58bc2407ea553b75f4722a1715c1bce3bbed0",
        "preprocessor_config.json": "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
    },
    "efficientloftr": {
        "README.md": "4b163ba4ce23d3edbcd4d6838c868bd0dc6db3d48ede53a6a73ef49268b701a0",
        "config.json": "eaa141ed38f64ec65efe7b663338e2b44d260ff2b26f5829624e5241ff29f1d8",
        "preprocessor_config.json": "22151d20a71d5d25bee2b5f5c3a5999befa3285597218a9d1ea63998f84dc606",
    },
}


def fetch(url, target, size=None, digest=None):
    def verify(path):
        if size is not None and path.stat().st_size != size:
            raise ValueError(f"Unexpected file size for {path.name}")
        checksum = hashlib.sha256()
        with path.open("rb") as file:
            for data in iter(lambda: file.read(1024 * 1024), b""):
                checksum.update(data)
        actual = checksum.hexdigest()
        if digest is not None and actual != digest:
            raise ValueError(f"Unexpected SHA-256 for {path.name}")
        return actual

    if target.is_file():
        return verify(target)
    temp = target.with_suffix(target.suffix + ".part")
    try:
        with urlopen(url, timeout=60) as response, temp.open("wb") as file:
            shutil.copyfileobj(response, file, length=1024 * 1024)
        actual = verify(temp)
        temp.replace(target)
        return actual
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hub", default="https://huggingface.co")
    parser.add_argument("--dino", choices=("dinov2", "dinov2-large"), default="dinov2")
    args = parser.parse_args()
    if not args.hub.startswith("https://"):
        parser.error("The Hub URL must use HTTPS")
    manifest = []
    args.output.mkdir(parents=True, exist_ok=True)
    license_sha = fetch(LICENSE_URL, args.output / "LICENSE-APACHE-2.0.txt", digest=LICENSE_SHA256)
    for name in (args.dino, "efficientloftr"):
        repo, revision, size, digest = MODELS[name]
        directory = args.output / name
        directory.mkdir(exist_ok=True)
        source = f"https://huggingface.co/{repo}/resolve/{revision}"
        endpoint = f"{args.hub.rstrip('/')}/{repo}/resolve/{revision}"
        checksums = {}
        for file in ("README.md", "config.json", "preprocessor_config.json", "model.safetensors"):
            is_weight = file == "model.safetensors"
            expected = digest if is_weight else METADATA_SHA256[name][file]
            checksums[file] = fetch(f"{endpoint}/{file}", directory / file,
                                    size if is_weight else None, expected)
        manifest.append({"directory": name, "repository": repo, "revision": revision,
                         "source": source, "weight_bytes": size, "license": "Apache-2.0",
                         "license_sha256": license_sha, "sha256": checksums})
        print(f"Verified {repo}@{revision}")
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
