"""Melatih model dari data.tsv lalu menyimpannya ke model.pt."""
import random

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

from model import EOS, PAD, SOS, Seq2Seq, buat_kosakata, tokenisasi

EPOCH, BATCH, LR = 40, 32, 0.005


def main():
    random.seed(42)
    torch.manual_seed(42)

    with open("data.tsv", encoding="utf-8") as f:
        pasangan = [b.rstrip("\n").split("\t") for b in f if "\t" in b]

    # Sisihkan 5% kalimat (tidak dilatih) untuk menguji generalisasi
    unik = sorted({tuple(p) for p in pasangan})
    random.shuffle(unik)
    uji = [p for p in unik if pasangan.count(list(p)) == 1][: len(unik) // 20]
    latih = [p for p in pasangan if tuple(p) not in set(uji)]

    en = buat_kosakata(p[0] for p in pasangan)
    ind = buat_kosakata(p[1] for p in pasangan)
    en_idx = {k: i for i, k in enumerate(en)}
    id_idx = {k: i for i, k in enumerate(ind)}

    def ke_tensor(p):
        x = [en_idx[k] for k in tokenisasi(p[0])] + [EOS]
        y = [SOS] + [id_idx[k] for k in tokenisasi(p[1])] + [EOS]
        return torch.tensor(x), torch.tensor(y)

    dataset = [ke_tensor(p) for p in latih]
    model = Seq2Seq(len(en), len(ind))
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)

    for epoch in range(1, EPOCH + 1):
        model.train()
        random.shuffle(dataset)
        total, n = 0.0, 0
        for i in range(0, len(dataset), BATCH):
            xs, ys = zip(*dataset[i:i + BATCH])
            panjang = torch.tensor([len(x) for x in xs])
            x = pad_sequence(xs, batch_first=True, padding_value=PAD)
            y = pad_sequence(ys, batch_first=True, padding_value=PAD)
            out = model(x, panjang, y[:, :-1])          # teacher forcing
            loss = loss_fn(out.flatten(0, 1), y[:, 1:].flatten())
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total, n = total + loss.item(), n + 1
        if epoch % 5 == 0:
            print(f"Epoch {epoch:3d}/{EPOCH}  loss {total / n:.4f}")

    torch.save({"en": en, "id": ind, "bobot": model.state_dict()}, "model.pt")
    print("Model disimpan ke model.pt")

    from model import Penerjemah
    p = Penerjemah()
    benar = sum(p.terjemahkan(a) == b for a, b in uji)
    print(f"Akurasi pada kalimat yang tidak dilatih: {benar}/{len(uji)}")


if __name__ == "__main__":
    main()