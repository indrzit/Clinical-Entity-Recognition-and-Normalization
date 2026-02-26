def ground_mentions(lumus,
                    mentions,
                    collection="hpo",
                    k=5,
                    embedding_fields=("label", "definition", "synonyms"),
                    linking_fields=("label", "definition"),
                    with_backup=True,
                    clean_output=True):

    if not mentions:
        return []

    return lumus.ground(
        mentions=mentions,
        collection=collection,
        k=k,
        embedding_fields=embedding_fields,
        linking_fields=linking_fields,
        with_backup=with_backup,
        clean_output=clean_output
    )
