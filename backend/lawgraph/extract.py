"""Normalize plain UTF-8 documents before chunking."""


def plain_text(raw):
    text = raw.decode("utf-8-sig")
    if text.lstrip().startswith("%PDF-") or any(
        ord(char) < 32 and not char.isspace() for char in text
    ):
        raise ValueError("Expected text")
    return text


def chunks(source):
    result = []
    for page, (text, method) in enumerate(source, 1):
        text = " ".join(text.split())
        while text:
            end = min(len(text), 650)
            if end < len(text):
                cut = max(text.rfind(". ", 300, end), text.rfind(" ", 500, end))
                if cut > 0:
                    end = cut + 1
            result.append((page, method, text[:end].strip()))
            if len(result) > 100:
                raise ValueError("Chunk limit")
            if end == len(text):
                break
            text = text[end - 60 :].strip()
    if not result:
        raise ValueError("No readable content")
    return result
