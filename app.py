
def read_news_file(file, filename):
    if isinstance(file, pd.DataFrame):
        df = file.copy()
    else:
        df = pd.read_csv(file)

    df.columns = [
        str(c).strip().lower()
        for c in df.columns
    ]

    name = filename.lower()

    if "fake" in name:
        df["label"] = 0
    elif "true" in name or "real" in name:
        df["label"] = 1
    else:
        label_column = next(
            (c for c in ["label", "class", "target"] if c in df.columns),
            None
        )

        if label_column is None:
            return pd.DataFrame(columns=["content", "label"])

        df["label"] = df[label_column].apply(normalize_label)

    if "title" not in df.columns:
        df["title"] = ""

    if "text" not in df.columns:
        possible = [
            c for c in ["article", "content", "news", "body"]
            if c in df.columns
        ]
        df["text"] = df[possible[0]] if possible else ""

    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)

    df["content"] = (
        df["title"] + " " + df["text"]
    ).apply(clean_text)

    df = df[df["label"].isin([0, 1])].copy()
    df = df[df["content"].str.split().str.len() >= 10]

    return df[["content", "label"]]
