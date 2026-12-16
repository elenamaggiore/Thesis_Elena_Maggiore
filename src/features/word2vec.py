
"""Word2Vec CBOW vectorizer.

Supporta due rappresentazioni:
1. Document embedding: media dei vettori delle parole (n_documents, vector_size).
2. Sequential embedding: matrice token × vector_size per documento.

La rappresentazione sequenziale è destinata alla TextCNN1D,
che applica le convoluzioni sull'asse dei token.

Parametri di default = Tabella 8 del paper:
vector_size 500, window 5, min_count 1, epochs 10,
alpha 0.025, min_alpha 0.0001, CBOW (sg=0), 4 workers.
"""

from __future__ import annotations

import numpy as np


def _to_sentences(token_docs, max_len: int = 500):
    """Spezza i documenti lunghi in segmenti per il training Word2Vec."""
    for doc in token_docs:
        for i in range(0, len(doc), max_len):
            part = doc[i:i + max_len]
            if part:
                yield part


class Word2VecVectorizer:

    def __init__(
        self,
        vector_size=500,
        window=5,
        min_count=1,
        workers=4,
        epochs=10,
        alpha=0.025,
        min_alpha=0.0001,
        sg=0,
        seed=42
    ):
        self.params = dict(
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            workers=workers,
            epochs=epochs,
            alpha=alpha,
            min_alpha=min_alpha,
            sg=sg,
            seed=seed
        )

        self.model = None

    @property
    def vector_size(self):
        return self.params["vector_size"]

    def fit(self, token_docs: list[list[str]]) -> "Word2VecVectorizer":
        """Addestra Word2Vec esclusivamente sul corpus fornito."""

        from gensim.models import Word2Vec

        sentences = list(_to_sentences(token_docs))

        if not sentences:
            raise ValueError(
                "Corpus vuoto: nessun token su cui addestrare Word2Vec"
            )

        self.model = Word2Vec(
            sentences=sentences,
            **self.params
        )

        return self

    def _get_word_vectors(self, doc):
        """Estrae i vettori delle parole presenti nel vocabolario."""

        if self.model is None:
            raise RuntimeError("Chiama prima fit()")

        wv = self.model.wv

        vectors = [
            wv[word]
            for word in doc
            if word in wv.key_to_index
        ]

        if not vectors:
            return np.zeros(
                (0, self.vector_size),
                dtype=np.float32
            )

        return np.asarray(vectors, dtype=np.float32)

    def transform(self, token_docs: list[list[str]]) -> np.ndarray:
        """
        Rappresentazione aggregata.

        Restituisce:
            ndarray (n_documents, vector_size)

        Ogni documento è rappresentato dalla media
        degli embedding delle sue parole.
        """

        if self.model is None:
            raise RuntimeError("Chiama prima fit()")

        out = np.zeros(
            (len(token_docs), self.vector_size),
            dtype=np.float32
        )

        for i, doc in enumerate(token_docs):

            vectors = self._get_word_vectors(doc)

            if len(vectors) > 0:
                out[i] = vectors.mean(axis=0)

        return out

    def transform_sequences(
        self,
        token_docs: list[list[str]]
    ) -> list[np.ndarray]:
        """
        Rappresentazione sequenziale per TextCNN.

        Restituisce una lista di matrici:

            documento 1: (n_token_1, vector_size)
            documento 2: (n_token_2, vector_size)
            ...

        NON effettua la media degli embedding.
        Mantiene l'ordine originale delle parole.

        I token fuori dal vocabolario Word2Vec vengono ignorati.
        """

        if self.model is None:
            raise RuntimeError("Chiama prima fit()")

        return [
            self._get_word_vectors(doc)
            for doc in token_docs
        ]

    def transform_sequences_chunked(
        self,
        token_docs: list[list[str]],
        chunk_size: int = 256,
        stride: int | None = None
    ) -> tuple[list[np.ndarray], list[int]]:
        """
        Divide ogni documento in blocchi di embedding.

        Args:
            token_docs:
                Documenti tokenizzati, uno per autore.

            chunk_size:
                Numero massimo di token per blocco.

            stride:
                Passo tra blocchi consecutivi.
                Default: uguale a chunk_size (no overlap).

        Returns:
            chunks:
                Lista di matrici (n_token_blocco, vector_size).

            author_ids:
                Indice del documento/autore di appartenenza
                per ogni blocco.

        Nota:
            L'indice restituito è relativo all'ordine di token_docs.
            Conservare gli ID originali degli autori separatamente.
        """

        if self.model is None:
            raise RuntimeError("Chiama prima fit()")

        if chunk_size <= 0:
            raise ValueError("chunk_size deve essere positivo")

        if stride is None:
            stride = chunk_size

        if stride <= 0 or stride > chunk_size:
            raise ValueError(
                "stride deve essere positivo e <= chunk_size"
            )

        chunks = []
        author_ids = []

        for author_idx, doc in enumerate(token_docs):

            # Mantiene l'ordine dei token e rimuove
            # solamente quelli assenti dal vocabolario.
            vectors = self._get_word_vectors(doc)

            if len(vectors) == 0:
                continue

            for start in range(0, len(vectors), stride):

                chunk = vectors[start:start + chunk_size]

                if len(chunk) == 0:
                    continue

                chunks.append(
                    np.asarray(chunk, dtype=np.float32)
                )

                author_ids.append(author_idx)

                # Evita di creare un blocco finale
                # eccessivamente piccolo.
                if start + chunk_size >= len(vectors):
                    break

        return chunks, author_ids
