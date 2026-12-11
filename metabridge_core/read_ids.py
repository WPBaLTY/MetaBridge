"""Fragment identifiers shared by BAM recruitment and read evidence."""

QNAME_MODES = ("mate_normalized", "literal")


def fragment_id(qname: str, mode: str = "mate_normalized") -> str:
    if mode == "literal":
        return qname
    if mode != "mate_normalized":
        raise ValueError(f"Unknown qname_mode: {mode!r}")
    fields = qname.split(None, 1)
    name = fields[0] if fields else ""
    if name.endswith(("/1", "/2")):
        name = name[:-2]
    if not name:
        raise ValueError("Empty fragment identifier")
    return name
