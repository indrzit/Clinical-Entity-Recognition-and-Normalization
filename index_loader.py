

import os
from index import SemanticIndex

def load_hpo_index(path="~/hpo_db",
                   embedding_model="all-MiniLM-L6-v2"):

    return SemanticIndex(
        path=os.path.expanduser(path),
        model=embedding_model
    )
