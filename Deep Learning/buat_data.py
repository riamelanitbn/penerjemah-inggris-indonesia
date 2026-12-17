"""Membuat dataset latih english<TAB>indonesia ke file data.tsv."""

# ============================================================
# TAMBAHKAN KALIMAT ANDA SENDIRI DI SINI
# (huruf kecil, tanpa tanda baca, akhiri tiap baris dengan koma)
# ============================================================
KALIMAT_SAYA = [
    ("i am a student", "saya seorang mahasiswa"),
    ("i live in jakarta", "saya tinggal di jakarta"),
    ("i am learning deep learning", "saya sedang belajar deep learning"),
]

# Nama yang bisa dikenali pada kalimat perkenalan
NAMA = ["tina", "budi", "siti", "andi", "dewi", "rina", "agus", "putri"]

SUBJEK = [("i", "saya"), ("you", "kamu"), ("we", "kami"), ("they", "mereka"),
          ("he", "dia"), ("she", "dia")]

# Daftar objek: (english, indonesia)
BENDA_MAKAN = [("rice", "nasi"), ("bread", "roti"), ("fish", "ikan"),
               ("an apple", "apel"), ("chicken", "ayam"), ("noodles", "mie")]
BENDA_MINUM = [("water", "air"), ("milk", "susu"), ("coffee", "kopi"), ("tea", "teh")]
BENDA = [("a book", "buku"), ("a car", "mobil"), ("a house", "rumah"),
         ("a bag", "tas"), ("a phone", "ponsel"), ("a cat", "kucing")]

# (kata kerja, bentuk orang ketiga, indonesia, daftar objek)
KERJA = [
    ("eat", "eats", "makan", BENDA_MAKAN),
    ("drink", "drinks", "minum", BENDA_MINUM),
    ("buy", "buys", "membeli", BENDA + BENDA_MAKAN),
    ("see", "sees", "melihat", BENDA),
    ("like", "likes", "suka", BENDA + BENDA_MAKAN + BENDA_MINUM),
    ("want", "wants", "ingin", BENDA + BENDA_MAKAN + BENDA_MINUM),
    ("have", "has", "punya", BENDA),
]
SIFAT = [("happy", "senang"), ("sad", "sedih"), ("hungry", "lapar"),
         ("tired", "lelah"), ("busy", "sibuk"), ("sick", "sakit"),
         ("ready", "siap"), ("angry", "marah")]
BE = {"i": "am", "he": "is", "she": "is", "you": "are", "we": "are", "they": "are"}
FRASA = [
    ("hello", "halo"), ("good morning", "selamat pagi"),
    ("good afternoon", "selamat siang"), ("good night", "selamat malam"),
    ("thank you", "terima kasih"), ("you are welcome", "sama sama"),
    ("how are you", "apa kabar"), ("i am fine", "saya baik baik saja"),
    ("what is your name", "siapa nama kamu"), ("see you later", "sampai jumpa"),
    ("i love you", "aku cinta kamu"), ("where are you", "kamu di mana"),
    ("i am sorry", "saya minta maaf"), ("excuse me", "permisi"),
    ("yes", "ya"), ("no", "tidak"), ("please help me", "tolong bantu saya"),
    ("i do not know", "saya tidak tahu"), ("how much is this", "berapa harga ini"),
    ("where is the toilet", "di mana toiletnya"),
]
SAPA = [("", ""), ("hello ", "halo "), ("hallo ", "halo "), ("hi ", "hai ")]


def buat_pasangan():
    data = (FRASA + KALIMAT_SAYA) * 15  # diulang agar cukup sering dipelajari

    for en_s, id_s in SUBJEK:
        tiga = en_s in ("he", "she")
        for v, v3, id_v, objek in KERJA:
            for en_o, id_o in objek:
                data.append((f"{en_s} {v3 if tiga else v} {en_o}",
                             f"{id_s} {id_v} {id_o}"))
                bantu = "does" if tiga else "do"
                data.append((f"{en_s} {bantu} not {v} {en_o}",
                             f"{id_s} tidak {id_v} {id_o}"))
        for en_a, id_a in SIFAT:
            data.append((f"{en_s} {BE[en_s]} {en_a}", f"{id_s} {id_a}"))
            data.append((f"{en_s} {BE[en_s]} not {en_a}", f"{id_s} tidak {id_a}"))

    # Kalimat perkenalan
    for nama in NAMA:
        for en_s, id_s in SAPA:
            data.append((f"{en_s}my name is {nama}", f"{id_s}nama saya {nama}"))
            data.append((f"{en_s}i am {nama}", f"{id_s}saya {nama}"))

    return data


if __name__ == "__main__":
    data = buat_pasangan()
    with open("data.tsv", "w", encoding="utf-8") as f:
        f.writelines(f"{en}\t{ind}\n" for en, ind in data)
    print(f"{len(data)} pasangan kalimat disimpan ke data.tsv")