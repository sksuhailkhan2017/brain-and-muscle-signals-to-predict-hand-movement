"""This python script downloads the WAY-EEG-GAL dataset from figshare"""

import urllib.request
from pathlib import Path
import shutil
import sys

# File ids and sizes come from the Figshare API:
# https://api.figshare.com/v2/collections/988376/articles  (one article per participant)
# https://api.figshare.com/v2/articles/<article id>/files  (name, size, download_url)

BASE_URL = "https://ndownloader.figshare.com/files/"

# participant number (as the index of the list + 1, i.e, index 0 is participant 1): [file id, size in bytes]
PARTICIPANTS_IDS_AND_SIZES = [
    [3229301, 838738355],
    [3229304, 949516152],
    [3229307, 743891763],
    [3229310, 802120619],
    [3229313, 842392342],
    [3209486, 862474753],
    [3209501, 1036731427],
    [3209504, 781620401],
    [3209495, 832268248],
    [3209492, 852411764],
    [3209498, 888190528],
    [3209489, 908902695]
]


def download_file(url: str, expected_size: int, zip_path: Path):
    if zip_path.exists() and zip_path.stat().st_size == expected_size:
        print(f"{zip_path.name} already downloaded, skipping")
        return

    temp_path = Path(str(zip_path) + ".part")

    print(f"Downloading {zip_path.name} ...")
    
    with urllib.request.urlopen(url) as response:
        with open(temp_path, "wb") as out_file:
            shutil.copyfileobj(response, out_file)

    actual_size = temp_path.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(
            f"{zip_path.name} is incomplete: expected {expected_size} bytes, got {actual_size}"
        )

    temp_path.replace(zip_path)
    print(f"Saved {zip_path}")


def main():
    if len(sys.argv) > 1:
        download_folder_path = Path(sys.argv[1])
    else:
        download_folder_path = Path("data/raw")

    download_folder_path.mkdir(parents=True, exist_ok=True)

    for i in range(len(PARTICIPANTS_IDS_AND_SIZES)):
        url = BASE_URL + str(PARTICIPANTS_IDS_AND_SIZES[i][0])
        zip_path = download_folder_path / f"P{i+1}.zip"
        download_file(url, PARTICIPANTS_IDS_AND_SIZES[i][1], zip_path)


if __name__ == "__main__":
    main()
    