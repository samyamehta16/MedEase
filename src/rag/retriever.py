"""
src/rag/retriever.py

Retrieval-Augmented Generation (RAG) pipeline.
Indexes clinical guidelines into ChromaDB and retrieves
relevant context chunks before summarization.
"""

from __future__ import annotations
from pathlib import Path
from loguru import logger


# ---------------------------------------------------------------------------
# Static knowledge base — expand this with your institution's guidelines
# ---------------------------------------------------------------------------

MEDICAL_KNOWLEDGE_BASE = [
    {
        "id": "kb_001",
        "text": (
            "Anaemia is defined as Haemoglobin below 13.5 g/dL in adult males "
            "and below 12.0 g/dL in adult females. Iron deficiency anaemia presents "
            "with low MCV (microcytic, hypochromic). B12 or folate deficiency causes "
            "macrocytic anaemia. Chronic disease anaemia is typically normocytic."
        ),
        "source": "WHO Anaemia Guidelines",
    },
    {
        "id": "kb_002",
        "text": (
            "Leucocytosis (WBC above 11,000 per microlitre) suggests infection, "
            "inflammation, or haematological malignancy. Neutrophilia indicates "
            "bacterial infection. Lymphocytosis suggests viral aetiology. "
            "Eosinophilia points to parasitic infection or allergic disease."
        ),
        "source": "Harrison's Internal Medicine",
    },
    {
        "id": "kb_003",
        "text": (
            "Thrombocytopenia (platelets below 150,000 per microlitre) increases "
            "bleeding risk. Severe thrombocytopenia below 50,000 may cause spontaneous "
            "bleeding. Causes include ITP, DIC, heparin-induced thrombocytopenia, "
            "bone marrow failure, and hypersplenism."
        ),
        "source": "ASH Guidelines",
    },
    {
        "id": "kb_004",
        "text": (
            "Diabetes mellitus is diagnosed with fasting glucose at or above 126 mg/dL, "
            "random glucose at or above 200 mg/dL with symptoms, or HbA1c at or above "
            "6.5 percent. Pre-diabetes: FBG 100-125 mg/dL or HbA1c 5.7-6.4 percent. "
            "Metformin is first-line therapy. Target HbA1c below 7 percent for most patients."
        ),
        "source": "ADA Standards of Medical Care 2024",
    },
    {
        "id": "kb_005",
        "text": (
            "Dyslipidaemia management: LDL above 190 mg/dL warrants high-intensity "
            "statin therapy. For cardiovascular disease patients, target LDL below "
            "70 mg/dL. Triglycerides above 500 mg/dL risk acute pancreatitis. "
            "Total cholesterol above 240 mg/dL is high risk."
        ),
        "source": "ACC/AHA Cholesterol Guidelines 2019",
    },
    {
        "id": "kb_006",
        "text": (
            "Renal function: eGFR below 60 mL/min/1.73m2 for more than 3 months defines "
            "Chronic Kidney Disease. CKD stages: G1 (above 90), G2 (60-89), G3a (45-59), "
            "G3b (30-44), G4 (15-29), G5 (below 15). Creatinine elevation and decreased "
            "eGFR indicate renal impairment. Monitor potassium in advanced CKD."
        ),
        "source": "KDIGO CKD Guidelines",
    },
    {
        "id": "kb_007",
        "text": (
            "Elevated ALT and AST indicate hepatocellular damage. ALT above 3 times "
            "upper limit of normal is significant. AST to ALT ratio above 2 suggests "
            "alcoholic hepatitis. Elevated ALP and GGT indicate cholestasis. "
            "Total bilirubin above 2.5 mg/dL causes clinical jaundice."
        ),
        "source": "EASL Liver Guidelines",
    },
    {
        "id": "kb_008",
        "text": (
            "Hypothyroidism: TSH above 4.5 mIU/L with low Free T4. Symptoms include "
            "fatigue, weight gain, cold intolerance, and bradycardia. Hyperthyroidism: "
            "TSH below 0.5 mIU/L with elevated Free T4 or T3. Subclinical "
            "hypothyroidism: elevated TSH with normal T4; treat if TSH above 10 or symptomatic."
        ),
        "source": "ATA/ETA Thyroid Guidelines",
    },
    {
        "id": "kb_009",
        "text": (
            "Community-acquired pneumonia on chest X-ray shows lobar or segmental "
            "consolidation with air bronchograms. CURB-65 score guides severity: "
            "0-1 outpatient, 2 hospitalise, 3 or above consider ICU. "
            "First-line treatment: Amoxicillin or Amoxicillin-clavulanate plus Azithromycin."
        ),
        "source": "BTS/IDSA CAP Guidelines",
    },
    {
        "id": "kb_010",
        "text": (
            "Hepatic steatosis on ultrasound: increased liver echogenicity compared "
            "to kidney, smooth hepatic surface, posterior beam attenuation. Graded I-III. "
            "NAFLD affects 25 percent of the global population and is associated with "
            "metabolic syndrome. Lifestyle modification is first-line treatment."
        ),
        "source": "EASL NAFLD Guidelines 2024",
    },
    {
        "id": "kb_011",
        "text": (
            "Hypertension: Stage 1 is 130-139/80-89 mmHg; Stage 2 is 140/90 mmHg or "
            "above. Hypertensive crisis is 180/120 mmHg or above. First-line: "
            "ACE inhibitors or ARBs for diabetic patients; CCBs or thiazides for "
            "general population. Target BP below 130/80 for high-risk patients."
        ),
        "source": "JNC 8 / ESC Hypertension Guidelines",
    },
    {
        "id": "kb_012",
        "text": (
            "Metformin is contraindicated in eGFR below 30 mL/min, hepatic failure, "
            "and before contrast dye use. Dose reduce when eGFR is 30-45. Monitor "
            "vitamin B12 levels with long-term use. Statins carry myopathy risk "
            "especially with fibrates or cyclosporine; monitor CK if muscle pain develops."
        ),
        "source": "BNF Clinical Drug Interactions",
    },
]


# ---------------------------------------------------------------------------
# Retriever class
# ---------------------------------------------------------------------------

class MedicalRAGRetriever:
    """
    Builds and queries a ChromaDB collection of clinical guidelines.
    The collection is persisted to disk so it survives restarts.
    """

    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2", persist_dir: str = "data/chroma_db"):
        self.embedding_model_name = embedding_model
        self.persist_dir = persist_dir
        self._embed_model = None
        self._client = None
        self._collection = None

    # ------------------------------------------------------------------
    # Lazy init
    # ------------------------------------------------------------------

    def _get_embed_model(self):
        if self._embed_model is None:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading embedding model: {self.embedding_model_name}")
            self._embed_model = SentenceTransformer(self.embedding_model_name)
        return self._embed_model

    def _get_collection(self):
        if self._collection is not None:
            return self._collection

        import chromadb
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=self.persist_dir)
        self._collection = self._client.get_or_create_collection(
            name="medease_knowledge",
            metadata={"hnsw:space": "cosine"},
        )

        # Index if empty
        if self._collection.count() == 0:
            self._index_knowledge_base()

        return self._collection

    def _index_knowledge_base(self):
        """Index all knowledge base entries into ChromaDB."""
        model = self._get_embed_model()
        texts = [k["text"] for k in MEDICAL_KNOWLEDGE_BASE]
        ids = [k["id"] for k in MEDICAL_KNOWLEDGE_BASE]
        metadatas = [{"source": k["source"]} for k in MEDICAL_KNOWLEDGE_BASE]
        embeddings = model.encode(texts).tolist()

        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        logger.info(f"Indexed {len(MEDICAL_KNOWLEDGE_BASE)} knowledge chunks")

    def add_document(self, doc_id: str, text: str, source: str):
        """Add a custom document to the knowledge base at runtime."""
        model = self._get_embed_model()
        collection = self._get_collection()
        embedding = model.encode([text]).tolist()
        collection.upsert(
            ids=[doc_id],
            embeddings=embedding,
            documents=[text],
            metadatas=[{"source": source}],
        )
        logger.info(f"Added document: {doc_id}")

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(self, query: str, n_results: int = 3) -> list[dict]:
        """
        Retrieve the most relevant knowledge chunks for a query.

        Returns a list of dicts: {text, source, distance}
        """
        model = self._get_embed_model()
        collection = self._get_collection()
        query_emb = model.encode([query]).tolist()
        results = collection.query(query_embeddings=query_emb, n_results=n_results)
        output = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            output.append({"text": doc, "source": meta["source"], "distance": dist})
        return output

    def retrieve_as_context(self, query: str, n_results: int = 3) -> str:
        """Return retrieved chunks as a single formatted string."""
        chunks = self.retrieve(query, n_results)
        lines = [f"[{c['source']}]: {c['text']}" for c in chunks]
        return "\n\n".join(lines)
