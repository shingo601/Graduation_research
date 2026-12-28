from hashlib import file_digest
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "hao-li/AIDev"
REVISION = "68ed5f4b80d27a9e057fc57567f38bd322ac73ec" #AIDev v3

EXPECTED_SHA256 ={
    "pull_request.parquet":
        "08f520b5ef36b6281f82090db09ac14aefc3534ee113886e7bc85131fd8d214c",
    "pr_commit_details.parquet":
        "28efcc5b23c657fad8aa3da374fad40d164934e5aeefc5e23ad55ec69a592836",
}

def main():
    for filename, expected_hash in EXPECTED_SHA256.items():
        path = Path(hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            revision=REVISION,
            filename=filename,
        ))

        with path.open("rb") as file:
            actual_hash = file_digest(file, "sha256").hexdigest()

        if actual_hash != expected_hash:
            raise ValueError(
                f"{filename}: SHA-256 mismatch\n"
                f" expected: {expected_hash}\n"
                f" actual: {actual_hash}"
            )

        print(f"OK {filename}")
        print(f"  {path}")

if __name__ == "__main__":
    main()