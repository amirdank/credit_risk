"""Get the original LendingClub file"""

import hashlib
import shutil
from pathlib import Path
from urllib.request import urlopen

URL = ("https://media.githubusercontent.com/media/shawn-y-sun/"
       "Credit_Risk_Model_LoanDefaults/main/loan_data_2007_2014.csv")
SHA = "43ecf2dcf074c87215078f33019c1282d9edb0d3569ce052d5ad6a597004c545"


def get_csv():
    """Download once and check the file against the Git LFS checksum"""
    path = Path("data/loan_data_2007_2014.csv")
    path.parent.mkdir(exist_ok=True)
    source = path if path.exists() else path.with_suffix(".part")
    if not path.exists():
        try:
            with urlopen(URL, timeout=120) as response, source.open("wb") as out:
                shutil.copyfileobj(response, out)
        except OSError as error:
            raise RuntimeError(f"Download failed. Save the CSV as {path}") from error
    with source.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != SHA:
            raise ValueError("The CSV is incomplete or differs from the original file")
    if source != path:
        source.replace(path)
    return path
