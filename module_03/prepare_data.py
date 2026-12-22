"""Copy only the teaching data from the course ZIP. Existing files are preserved."""
import argparse
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


def prepare(archive, root):
    written = 0
    with ZipFile(archive, metadata_encoding="cp866") as source:
        for entry in source.infolist():
            parts = PurePosixPath(entry.filename).parts
            if parts[:1] == (root.name,):
                parts = parts[1:]
            if len(parts) != 3 or parts[0] != "data":
                continue
            if parts[1] not in {"corpus", "sources", "generated"}:
                continue
            dest = root.joinpath(*parts).resolve()
            if not dest.is_relative_to(root) or dest.suffix not in {".json", ".md", ".pdf"}:
                continue
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            data = source.read(entry)
            with dest.open("xb") as out:
                out.write(data)
            written += 1
    count = len(list((root / "data/corpus").glob("*.json")))
    print(f"Добавлено файлов: {written}. Документов в корпусе: {count}")
    if count < 28:
        raise SystemExit("Ожидалось 28 документов. Проверьте архив занятия.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    prepare(parser.parse_args().archive, Path(__file__).resolve().parent)
