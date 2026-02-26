
from concept_identifier import Lumus

def initialize_lumus(indexer,
                     generative_model="llama-3.3-70b-versatile",
                     embedding_model="all-MiniLM-L6-v2"):

    return Lumus(
        generative_model=generative_model,
        embedding_model=embedding_model,
        indexer=indexer
    )
