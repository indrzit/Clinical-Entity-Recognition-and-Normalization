

def extract_mentions(lumus, text,
                     categories=None,
                     define=True):

    return lumus.extract(
        text=text,
        categories=categories,
        define=define
    )
