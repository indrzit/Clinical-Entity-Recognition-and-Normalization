from groq import Groq
import logging
import re
import os

# ==============================
# Logging Setup
# ==============================

with open("logging.log", "w"):
    pass

for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)

logging.basicConfig(filename="logging.log", level=logging.INFO)
logger = logging.getLogger(__name__)

# ==============================
# PROMPTS
# ==============================

CONCEPT_PROMPT = (
    "As a clinical expert, write a single sentence definition "
    "that explains the meaning of the concept:"
)

DEFINE_PROMPT = (
    "Given the text and a list of entities extracted from it, "
    "write one concise sentence definition for each entity.\n\n"
    "Output format (strict):\n"
    "<entity>: <one sentence definition>\n\n"
    "Return only the formatted lines. "
    "Do not add headings, commentary, or extra text."
)

GROUNDING_PROMPT = (
    "As an expert clinician, your task is to accurately identify the concept mentioned "
    "in the provided text using the concepts listed below. "
    "Accuracy is paramount. If the text does not precisely refer to any of the concepts "
    "listed below, please return \"None\"; otherwise, return the corresponding concept ID "
    "in the following format:\n"
    "answer: <concept ID or None>\n"
    "confidence: <one of: HIGH, LOW, MEDIUM>\n"
)

# ==============================
# GROQ CLIENT
# ==============================

client = Groq(api_key=os.environ["GROQ_API_KEY"])


# ==============================
# LUMUS CLASS
# ==============================

class Lumus:

    def __init__(self, generative_model, embedding_model, indexer):
        self.generative_model = generative_model
        self.embedding_model = embedding_model
        self.si = indexer
        self.terminology = {}

    # -----------------------------
    # INIT VOCAB
    # -----------------------------
    def init_vocab(self, collection):
        for term in self.si.client.get_collection(collection).get(include=["metadatas"])["metadatas"]:
            self.terminology[term["label"].lower()] = term["id"]
            if syns := term.get("synonyms", ""):
                for syn in syns.split(", "):
                    self.terminology[syn.lower()] = term["id"]

    # -----------------------------
    # LLM CALL
    # -----------------------------
    def prompt(self, text, system, model=None):

        if model is None:
            model = self.generative_model

        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": text}
            ],
            temperature=0
        )

        return response.choices[0].message.content

    # -----------------------------
    # DEFINITION GENERATOR
    # -----------------------------
    def gen_definition(self, concept):
        return self.prompt(text=concept, system=CONCEPT_PROMPT)

    # -----------------------------
    # BUILD GROUNDING PROMPT
    # -----------------------------
    def gen_grounding_prompt(self, mention, concepts, linking_fields=None, examples=None):

        system_prompt = GROUNDING_PROMPT

        if examples:
            system_prompt += "Here are some examples:\n" + "\n".join(examples) + "\n"

        if linking_fields is None:
            linking_fields = ("label", "definition")

        candidates_block = []

        for concept in concepts:
            candidates_block.append(f'ID: {concept["ID"]}')
            candidates_block.append(self.si.get_description(concept, linking_fields) + "\n")

        system_prompt += "Below are the concepts:\n\n" + "\n".join(candidates_block)

        mention_text = f'\n\n[Text]\n{self.si.get_description(mention, fields=linking_fields)}'

        return {"mention_to_ground": mention_text, "prompt": system_prompt}

    # -----------------------------
    # RETRIEVE CANDIDATES
    # -----------------------------
    def grab_candidates(self, mentions, k, collection, fields=None, with_backup=False):

        def find_exact(input_string, vocab):
            source_string = " ".join(f"<{item.strip()}>" for item in vocab)
            pattern = f"<{input_string.lower()}>"
            match = re.search(pattern, source_string)
            if match:
                return vocab[match.group(0).strip("<>")]
            return ""

        knn = self.si.search_concepts(
            queries=mentions,
            k_neighbors=k,
            collection=collection,
            fields=fields,
            model=self.embedding_model
        )

        for m in range(len(mentions)):

            concepts = []
            for n in range(k):
                candidate = knn["metadatas"][m][n]
                concepts.append(candidate)

            if with_backup:
                if not self.terminology:
                    self.init_vocab(collection)

                candidates = [c["id"] for c in concepts]
                exact_match = find_exact(mentions[m]["label"], self.terminology)

                if exact_match:
                    if exact_match in candidates:
                        mentions[m]["few_shot"] = {
                            "id": exact_match,
                            "confidence": "HIGH",
                            "exact": True
                        }
                    else:
                        term_meta = self.si.client.get_collection(collection)\
                            .get(ids=[exact_match])["metadatas"][0]
                        concepts.insert(0, {k: v for k, v in term_meta.items() if v})

            mentions[m]["concepts"] = concepts

        return mentions

    # -----------------------------
    # CLEAN RESULT HELPER
    # -----------------------------
    def _clean_results(self, results):

        clean = []

        for m in results:
            if "few_shot" in m:
                clean.append({
                    "mention": m["label"],
                    "concept_id": m["few_shot"]["id"],
                    "confidence": m["few_shot"]["confidence"]
                })
            else:
                clean.append({
                    "mention": m["label"],
                    "concept_id": None,
                    "confidence": "NONE"
                })

        return clean

    # -----------------------------
    # GROUNDING
    # -----------------------------
    def ground(self, mentions, collection, k,
               embedding_fields=None,
               linking_fields=None,
               examples=None,
               confidence=("HIGH",),
               model=None,
               with_backup=False,
               clean_output=False):

        mentions = self.grab_candidates(
            mentions,
            k=k,
            collection=collection,
            fields=embedding_fields,
            with_backup=with_backup
        )

        results = []

        for m in mentions:

            if with_backup and m.get("few_shot"):
                results.append(m)
                continue

            pr = self.gen_grounding_prompt(
                mention=m,
                concepts=[
                    {k: c.get(k) for k in ["ID", "label", "definition", "synonyms"] if k in c}
                    for c in m["concepts"]
                ],
                examples=examples,
                linking_fields=linking_fields
            )

            response = self.prompt(
                pr["mention_to_ground"],
                system=pr["prompt"],
                model=model
            )

            uri = re.findall(r"(?<=answer: )[^\n]+", response)
            conf = re.findall(r"(?<=confidence: )[A-Z]+", response)

            if uri and conf and conf[0] in confidence and "none" not in uri[0].lower():
                m["few_shot"] = {
                    "id": uri[0],
                    "confidence": conf[0]
                }

            results.append(m)

        if clean_output:
            return self._clean_results(results)

        return results

    # -----------------------------
    # EXTRACTION
    # -----------------------------
    def extract(self, text, categories, define=False, model=None):

        system_prompt = (
            "From the text below, extract all mentions of the following entities "
            "in the following format:\n\n"
        )

        system_prompt += (
            categories[0]
            + " It must be semicolon-separated. "
            + "If no mention of "
            + categories[0].split(":")[0]
            + " is found in text, respond None."
        )

        system_prompt += "\n\nText:\n"

        mentions = self.prompt(text, system=system_prompt, model=model)

        mentions = mentions.split(":", 1)[-1].strip().split(";")
        mentions = [
            m.strip()
            for m in mentions
            if m.strip() and "none" not in m.lower()
        ]

        parsed_mentions = []

        if not mentions:
            return []

        if define:

            instruction = (
                f"\nHere is the text:\n{text}\n"
                f"Here is the list of entities:\n{', '.join(mentions)}"
            )

            defined_mentions = self.prompt(
                instruction,
                system=DEFINE_PROMPT,
                model=model
            )

            for mention in defined_mentions.split("\n"):

                mention = mention.strip()

                if not mention:
                    continue

                if ":" not in mention:
                    continue

                label, definition = mention.split(":", 1)

                label = label.strip()
                definition = definition.strip()

                if not label or not definition:
                    continue

                parsed_mentions.append({
                    "label": label,
                    "definition": definition
                })

        else:
            for mention in mentions:
                parsed_mentions.append({"label": mention.strip()})

        return parsed_mentions


