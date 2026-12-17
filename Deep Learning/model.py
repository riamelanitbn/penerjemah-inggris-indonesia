"""Model Seq2Seq LSTM (encoder-decoder) dengan attention."""
import re

import torch
import torch.nn as nn

PAD, SOS, EOS, UNK = 0, 1, 2, 3
KHUSUS = ["<pad>", "<sos>", "<eos>", "<unk>"]


def tokenisasi(teks):
    return re.findall(r"[a-z0-9]+", teks.lower())


def buat_kosakata(kalimat):
    kata = sorted({k for s in kalimat for k in tokenisasi(s)})
    return KHUSUS + kata


class Encoder(nn.Module):
    def __init__(self, n_kata, emb, hidden):
        super().__init__()
        self.embedding = nn.Embedding(n_kata, emb, padding_idx=PAD)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True)

    def forward(self, x, panjang):
        paket = nn.utils.rnn.pack_padded_sequence(
            self.embedding(x), panjang, batch_first=True, enforce_sorted=False)
        keluaran, state = self.lstm(paket)
        keluaran, _ = nn.utils.rnn.pad_packed_sequence(
            keluaran, batch_first=True, total_length=x.size(1))
        return keluaran, state


class Decoder(nn.Module):
    def __init__(self, n_kata, emb, hidden):
        super().__init__()
        self.embedding = nn.Embedding(n_kata, emb, padding_idx=PAD)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True)
        self.fc = nn.Linear(hidden * 2, n_kata)

    def forward(self, y, state, enc, mask):
        keluaran, state = self.lstm(self.embedding(y), state)
        # Attention: tiap kata keluaran "melihat" kata masukan yang relevan
        skor = keluaran @ enc.transpose(1, 2)
        bobot = skor.masked_fill(~mask.unsqueeze(1), -1e9).softmax(dim=-1)
        konteks = bobot @ enc
        return self.fc(torch.cat([keluaran, konteks], dim=-1)), state


class Seq2Seq(nn.Module):
    def __init__(self, n_en, n_id, emb=64, hidden=128):
        super().__init__()
        self.encoder = Encoder(n_en, emb, hidden)
        self.decoder = Decoder(n_id, emb, hidden)

    def forward(self, x, panjang, y):
        enc, state = self.encoder(x, panjang)
        out, _ = self.decoder(y, state, enc, x != PAD)
        return out


class Penerjemah:
    def __init__(self, path="model.pt"):
        data = torch.load(path, map_location="cpu", weights_only=True)
        self.en = {k: i for i, k in enumerate(data["en"])}
        self.id = data["id"]
        self.model = Seq2Seq(len(data["en"]), len(data["id"]))
        self.model.load_state_dict(data["bobot"])
        self.model.eval()

    @torch.no_grad()
    def terjemahkan(self, teks, maks=20):
        kata = tokenisasi(teks)
        if not kata:
            return ""
        asing = [k for k in kata if k not in self.en]
        if asing:
            return f"[kata belum dipelajari: {', '.join(asing)}]"
        x = torch.tensor([[self.en[k] for k in kata] + [EOS]])
        enc, state = self.model.encoder(x, torch.tensor([x.size(1)]))
        y, hasil = torch.tensor([[SOS]]), []
        for _ in range(maks):
            out, state = self.model.decoder(y, state, enc, x != PAD)
            y = out[:, -1:].argmax(dim=-1)
            if y.item() == EOS:
                break
            hasil.append(self.id[y.item()])
        return " ".join(hasil)