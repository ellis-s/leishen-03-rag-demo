"""
2
"""

from pathlib import Path

from pypdf import PdfReader


def load_documents(file_path: Path) -> tuple[str, dict]:

    loaders = {
        "txt": load_text,
        "pdf": load_pdf,
    }

    suffix = file_path.name.split(".")[-1]

    loader = loaders.get(suffix, None)

    if loader is None:
        raise ValueError(f"不支持的文件类型: {suffix}")

    return loader(file_path)


# 加载 txt 文件
def load_text(file_path: Path) -> tuple[str, dict]:

    file_name = file_path.name

    with open(file_path, "r", encoding="utf-8") as f:

        return f.read(), {
                "source": str(file_path),
                "type": "text",
                "file_name": file_name,
            }


def load_pdf(file_path: Path) -> tuple[str, dict]:
    """
    加载 pdf 文件
    """
    file_name = file_path.name

    pdf = PdfReader(str(file_path))

    content = "\n".join([page.extract_text() or "" for page in pdf.pages])
    metadata = {
        "source": str(file_path),
        "type": "pdf",
        "file_name": file_name,
    }
    return content, metadata


# 测试 txt 文件
def test_load_text() -> None:
    from src.utils.path import STATIC_DIR

    document, metadata = load_documents(STATIC_DIR / "python_faq.txt")
    print(document)
    print(metadata)


# 测试 pdf 文件
def _test_load_pdf() -> None:

    from src.utils.path import STATIC_DIR

    document, metadata = load_documents(STATIC_DIR / "员工假期管理制度.pdf")
    print(document)
    print(metadata)


if __name__ == "__main__":
    _test_load_pdf()
