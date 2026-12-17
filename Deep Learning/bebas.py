"""Mode Bebas: model siap pakai (Transformer) Helsinki-NLP/opus-mt-en-id."""
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

NAMA_MODEL = "Helsinki-NLP/opus-mt-en-id"


class PenerjemahBebas:
    def __init__(self):
        print("Memuat model Mode Bebas (pertama kali akan mengunduh)...")
        self.tokenizer = AutoTokenizer.from_pretrained(NAMA_MODEL)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(NAMA_MODEL)
        self.model.eval()

    @torch.no_grad()
    def terjemahkan(self, teks):
        if not teks.strip():
            return ""
        masukan = self.tokenizer(teks, return_tensors="pt", truncation=True)
        keluaran = self.model.generate(**masukan, max_length=512, num_beams=4)
        return self.tokenizer.decode(keluaran[0], skip_special_tokens=True)