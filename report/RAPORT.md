# Czy obrazy z modeli dyfuzyjnych pomagają rozpoznać rzadką rasę kota?

Raport techniczny, kurs *Synthetic Data Generation with Diffusion Models*.
Autor: Kacper Pawlak. Wszystkie tabele, komendy i obserwacje cząstkowe są w
[EXPERIMENTS.md](../EXPERIMENTS.md), a liczby w plikach CSV w [evidence/](../evidence/).

## 1. Pytanie i ustawienia

**Pytanie:** czy obrazy wygenerowane modelami dyfuzyjnymi poprawiają rozpoznawanie
rasy Egyptian Mau bez szkody dla pozostałych siedmiu ras kotów?

- **Dane:** 8 ras kotów z Oxford-IIIT Pet. Egyptian Mau ma 15 zdjęć
  treningowych, każda inna rasa 70. Każda metoda dodaje dokładnie **55**
  przykładów Mau, co wyrównuje liczebność klas.
- **Klasyfikator:** EfficientNet-B0 wstępnie wytrenowany na ImageNet, douczany
  przez 8 epok. Każdy przebieg to 5 modeli (seedy 0–4). Każde zdjęcie przechodzi
  w treningu losowy crop (75–100%), odbicie poziome i lekki ColorJitter.
- **Metryki:** recall Egyptian Mau (cel), macro-F1 dla 8 ras (czy reszta nie
  ucierpiała) oraz recall Bengala, czyli drugiej kropkowanej rasy, z którą Mau
  myli się najczęściej.
- **Skala niepewności:** walidacja ma 20 zdjęć Mau (1 zdjęcie = 0.05 recall),
  test 30 (1 zdjęcie = 0.033). Seedy zmieniają tylko trening, a nie zdjęcia,
  więc rozrzut między seedami zaniża prawdziwą niepewność.
- **Protokół:** jedna zmiana ustawienia naraz; wybór na walidacji zapisany w
  EXPERIMENTS.md przed uruchomieniem testu; każdy wybrany przebieg testowany raz
  i bez zmiany decyzji po wyniku testu.

## 2. Metody (Meetingi 1–4)

| Meeting | Metoda | Co dodaje do 15 zdjęć Mau | Sprawdzone ustawienia | Wybrany przebieg |
| --- | --- | --- | --- | --- |
| 1 | `real` | nic | – | `m1-real` |
| 1 | `oversample` | te same zdjęcia 3–4 razy (55 = 3×15 + 10) | – | `m1-oversample` |
| 1 | `augment` | kopie z dodatkową augmentacją | wariant bez cropu (sekcja 4.1) | `m1-augment` |
| 2 | text-to-image | koty narysowane z samego tekstu | guidance 3 / 7.5 / 12, 15 vs 30 kroków, 1 vs 4 prompty, SD 1.5 vs SDXL-Turbo | `m2-base` |
| 3 | img2img | obraz startuje od zdjęcia treningowego | strength 0.3 / 0.5 / 0.7 / 0.9 | `m3-strength-0.7` |
| 3 | IP-Adapter | zdjęcie jako wskazówka obrazowa | scale 0.3 / 0.5 / 0.7 / 1.0 | `m3-ip-0.3` |
| 4 | inpainting | prawdziwy kot, nowe tło (maska z trimapy) | 1 scena vs 3 sceny | `m4-background-one` |
| 4 | outpainting | zdjęcie pomniejszone, domalowane otoczenie | skala 1.25 / 1.5 / 2.0 | `m4-outpaint-1.25` |

- **`augment`** dodaje to, czego brakuje w standardowej augmentacji: obrót do
  ±15°, mocniejszy crop (skala 0.6–1.0), jasność i kontrast ±0.3, nasycenie ±0.2
  i rozmycie w 20% przypadków. Odcień (hue) się nie zmienia, bo kolor futra i
  kropki wyróżniają rasę.
- **`m2-base`:** Stable Diffusion 1.5, scheduler DPM, 30 kroków, guidance 7.5,
  110 obrazów. Cztery prompty na zmianę, każdy celujący w wygląd, którego
  baseline'y z Meetingu 1 nie rozpoznawały: srebrny Mau w domu, zbliżenie głowy w
  ciepłym świetle, brązowy kot zwinięty na kanapie, mały kot w pokoju.
- **Meetingi 3 i 4** używają tych samych promptów, seedów i ustawień co
  `m2-base`, więc zmienia się tylko to, jak mocno obraz trzyma się zdjęcia.
- Każda pula ma 110 obrazów, a trening losuje z niej 55. Do testu trafiał
  najlepszy przebieg każdego trybu na walidacji.

## 3. Wyniki na zbiorze testowym

Średnia z 5 seedów. Ostatnia kolumna to różnica recall Mau względem `oversample`
liczona seed po seedzie: średnia, zakres i w ilu seedach metoda była
wyżej / tak samo / niżej.

| Metoda | Recall Mau, walidacja | **Recall Mau, test** (SD; min–max) | Macro-F1, test (SD) | Recall Bengala | Recall − oversample |
| --- | ---: | ---: | ---: | ---: | --- |
| real | 0.490 | 0.500 (0.097; 0.433–0.667) | 0.857 (0.008) | 0.933 | −0.173 (0/0/5) |
| oversample | 0.670 | 0.673 (0.028; 0.633–0.700) | 0.877 (0.011) | 0.900 | punkt odniesienia |
| augment | 0.700 | 0.633 (0.024; 0.600–0.667) | 0.878 (0.013) | 0.887 | −0.040 (0/0/5) |
| text-to-image (`m2-base`) | 0.800 | 0.760 (0.080; 0.633–0.833) | 0.889 (0.013) | 0.927 | +0.087, od −0.033 do +0.167 (4/0/1) |
| img2img 0.7 | 0.810 | **0.767** (0.053; 0.700–0.833) | 0.887 (0.011) | 0.880 | +0.093, od 0 do +0.167 (4/1/0) |
| IP-Adapter 0.3 | 0.800 | 0.747 (0.045; 0.700–0.800) | **0.890** (0.008) | 0.913 | +0.073, od 0 do +0.167 (4/1/0) |
| inpainting, 1 scena | 0.730 | 0.747 (0.018; 0.733–0.767) | 0.887 (0.008) | 0.867 | +0.073, od +0.033 do +0.100 (5/0/0) |
| outpainting 1.25 | 0.670 | 0.660 (0.043; 0.600–0.700) | 0.872 (0.010) | 0.893 | −0.013 (0/3/2) |

![Wyniki końcowe na zbiorze testowym](../evidence/m5-final.png)

*Jedna kropka to jeden seed. Kolor oznacza meeting (szary 1, pomarańczowy 2,
niebieski 3, fioletowy 4). Po prawej zysk recall względem `oversample` z
zakresem między seedami.*

- **Cztery metody syntetyczne biją oba klasyczne baseline'y.** Text-to-image,
  img2img 0.7, IP-Adapter 0.3 i inpainting podnoszą recall Mau o +0.07 do +0.09
  względem `oversample` (2–3 z 30 zdjęć) i o +0.11 do +0.13 względem `augment`.
  Macro-F1 przy tym nie spada, tylko rośnie o około +0.01. IP 0.3 i inpainting
  są co najmniej tak dobre jak `oversample` w każdym seedzie, a text-to-image
  jest niższy w jednym.
- **Tych czterech metod nie da się uszeregować.** Leżą w zakresie 0.747–0.767,
  czyli w granicach jednego zdjęcia testowego, a rozrzut między seedami wynosi
  0.02–0.08.
- **Ceną bywa Bengal.** img2img 0.7 i inpainting obniżają recall Bengala (0.880
  i 0.867 przy 0.900 dla `oversample`). Text-to-image i IP 0.3 tego nie robią.
- **Outpainting nie pomaga:** wynik jest na poziomie `oversample`.
- **Skąd zysk:** głównie mniej zdjęć Mau branych za Russian Blue (4.2 → 2.2 na
  seed z `m2-base`). Pomyłki z Bengalem prawie się nie zmieniają (4.2 → 4.0).
  Niektóre zdjęcia są pomijane przez wszystkie przebiegi (na teście
  `Egyptian_Mau_215` i `_69`).

## 4. Co miało znaczenie

### 4.1 Meeting 1: samo wyrównanie klas, a nie augmentacja

- Wyrównanie klas daje najwięcej: recall rośnie o +0.17 (`oversample`) i +0.13
  (`augment`) względem `real`.
- **Dodatkowa augmentacja nie wygrywa z powtarzaniem zdjęć.** Na walidacji
  `augment` prowadził o 0.03 (0.6 zdjęcia), a na teście przegrał o 0.04 we
  wszystkich 5 seedach. Do tego częściej bierze Bengale za Mau (na walidacji 3.0
  na seed wobec 1.2).
- **Sprawdzenie jednej zmiany:** z `augment()` usunięto dodatkowy crop i
  wytrenowano nowy przebieg (`m1-augment-nocrop`). Porównano go z przebiegiem
  kontrolnym z oryginalną augmentacją na tym samym GPU, bo sama zmiana GPU
  przesuwa średnie o około 0.01.

  | Walidacja, to samo GPU | oversample | augment | augment bez cropu |
  | --- | ---: | ---: | ---: |
  | Recall Mau | 0.670 | 0.690 | 0.660 |
  | Macro-F1 | 0.894 | 0.877 | 0.885 |
  | Recall Bengala | 0.820 | 0.720 | 0.760 |
  | Bengale uznane za Mau (na seed) | 1.2 | 3.0 | 2.4 |

  Crop przybliża kropkowane futro, a czasem ucina głowę. Bez niego mniej
  Bengali jest branych za Mau, ale recall Mau spada o 0.03 (niższy w 3 seedach,
  w żadnym wyższy). Crop pomaga więc na niektórych zdjęciach Mau, ale uczy też
  reguły „kropki = Mau”, na której traci Bengal. Żaden wariant nie bije
  `oversample`, a wszystkie efekty są mniejsze niż jedno zdjęcie na seed.

### 4.2 Meeting 2: różnorodność, a nie jakość obrazu

- Wszystkie cztery ustawienia SD 1.5 (bazowe, guidance 3, guidance 12, 15
  kroków) dają recall 0.800 na walidacji. Różnice w macro-F1 są mniejsze niż
  jedno zdjęcie i zmieniają znak między seedami. Tańsze 15 kroków wystarczają.
- Recall tracą tylko mniej różnorodne pule: jeden prompt (0.780) i SDXL-Turbo
  (0.750). SDXL-Turbo daje najbardziej fotograficzne obrazy, ale przy każdym
  prompcie powtarza prawie ten sam obraz.
- Prompt „mały kot w pokoju” trafił w lukę danych: `Egyptian_Mau_15`, którego nie
  rozpoznawał żaden model z Meetingu 1, `m2-base` rozpoznaje w 5 z 5 seedów.
  Prompty, które model rysował najgorzej (zbliżenie głowy, brązowy zwinięty
  kot), nie pomogły na odpowiadających im zdjęciach.
- Na wybór `m2-base` zamiast wariantów wpłynęło to, że jest najstabilniejszy
  (0.800 we wszystkich seedach), a żadne zmienione ustawienie nie było wyraźnie
  lepsze.

### 4.3 Meeting 3: obrazy nie powinny być blisko prawdziwych zdjęć

| Walidacja, recall Mau | 0.3 | 0.5 | 0.7 | 0.9 / 1.0 |
| --- | ---: | ---: | ---: | ---: |
| img2img, strength | 0.720 | 0.760 | **0.810** | 0.810 |
| IP-Adapter, scale | **0.800** | 0.720 | 0.710 | 0.730 |

- img2img 0.3 kopiuje zdjęcie razem z podpisem fotografa i zachowuje się jak
  `oversample`. Recall rośnie, gdy pojawiają się nowe pozy i sceny (0.7).
  Przy 0.9 obrazy są już prawie jak z samego tekstu.
- IP-Adapter działa najlepiej słaby. Mocniejszy daje jednakowe, karykaturalne
  koty: przesadne plamy, ogromne uszy, ta sama siedząca poza.
- Na teście oba wybrane przebiegi biją baseline'y, ale nie `m2-base`. Zdjęcie
  użyte jako słaba wskazówka daje tyle samo co sam tekst, nie więcej.
- Tryby zawodzą różnie: img2img 0.7 kosztuje Bengala, a IP 0.3 chroni inne
  rasy (precyzja Mau 0.991, tyle samo co `oversample`).

### 4.4 Meeting 4: nowe koty ważniejsze niż nowe tła

- **Inpainting** (prawdziwy kot, nowe tło) na walidacji pomaga mniej niż nowe
  koty: 0.730 przy jednej scenie i 0.710 przy trzech, wobec 0.800 dla `m2-base`.
  Ma profil zbliżony do `augment`, łącznie ze szkodą dla Bengala. Jedna scena
  nie wypada gorzej niż trzy, a typowe pomyłki to Bengale w różnych miejscach,
  nie zdjęcia z kanapą. Nie widać więc skrótu „kanapa = Mau”, raczej „kropkowana
  tekstura gdziekolwiek = Mau”. To hipoteza, nie była osobno testowana.
- **Na teście inpainting wypadł lepiej:** 0.747, wyżej niż `oversample` we
  wszystkich seedach, z najmniejszym rozrzutem. Ma za to najniższy recall
  Bengala (0.867) i najwięcej innych zdjęć uznanych za Mau (1.8 na seed).
- **Outpainting** to praktycznie oversampling z ramką. Kot jest mniejszy, zostaje
  na starym tle, a często trafia do namalowanej ramki. Recall spada z każdą
  większą skalą: 0.670 → 0.660 → 0.630.

## 5. Błędy generowania i koszty

| Metoda | Generowanie 110 obrazów | Zablokowane | Widocznie wadliwe (na oko) | Główny błąd |
| --- | ---: | ---: | ---: | --- |
| text-to-image | 2.5 min | 0 | ok. 1/3 | paski zamiast kropek (zwykły pręgowany kot), plamy jak u Bengala, żółte oczy w zbliżeniach |
| img2img 0.7 | 1.8 min | 0 | ok. 15% | zdeformowane koty (figurka ceramiczna, „roztopione” pyski), plamy jak u Bengala |
| IP-Adapter 0.3 | 2.5 min | 0 | ok. 10% | karykaturalne pyski, rozety jak u Bengala |
| inpainting, 1 scena | 2.6 min | 3 | ok. 25% | futro wypełnia tło (16 ze 110), kanapy w panterkę |
| outpainting 1.25 | 2.6 min | 1 | ok. 30% | zdjęcie zamienione w obraz w ramce |

Czasy zmierzono na RTX 4070 Ti SUPER. Pulę `m2-base` wygenerowano w Colabie na T4,
więc do pomiaru czasu odtworzono ją z manifestu poza repozytorium. „Zablokowane” to
obrazy zastąpione przez filtr bezpieczeństwa (w inpaintingu wszystkie z jednego
zdjęcia, `Egyptian_Mau_117`). Wadliwe obrazy liczono na oko, na siatkach wszystkich 110
obrazów.

- **Obliczenia są tanie:** kilka minut na pulę, jednorazowe pobranie około 3 GB
  na model i 1.5–2.5 min na trening 5 seedów.
- **Prawdziwym kosztem jest jakość:** 10–30% obrazów w każdej puli jest
  widocznie błędnych, a nic ich nie odfiltrowało. Mimo to klasyfikator się
  poprawił.
- Inpainting wymaga maski dla każdego zdjęcia. Tutaj dały ją adnotacje zbioru,
  a w prawdziwym projekcie trzeba by ją przygotować.

## 6. Czy wybory z walidacji utrzymały się na teście?

![Walidacja kontra test](../evidence/m5-val-vs-test.png)

- **Na poziomie grup tak.** Metody rysujące nowe koty są na miejscach 1–3 na obu
  zbiorach, baseline'y i outpainting w środku, a `real` na końcu.
- **Wewnątrz grup nie.** Inpainting awansował z 4. miejsca na 3. ex aequo, a
  `augment` spadł poniżej `oversample`.
- **Wybrane przebiegi straciły 0.04–0.05 recall między walidacją a testem.** Tego
  można się spodziewać, gdy bierze się najlepszy z kilku zaszumionych wyników.
  Ale niewybrany `augment` też spadł (−0.07), a wybrany inpainting wzrósł
  (+0.02). Przy 20 i 30 zdjęciach o kolejności decyduje kilka trudnych zdjęć,
  więc szum jest tak duży jak to obciążenie selekcją.

## 7. Rekomendacja

**Używać danych syntetycznych, ale przed oparciem się na nich poprawić sposób ich
sprawdzania.**

- **Wynik:** 55 obrazów text-to-image zamiast powtarzania 15 zdjęć podnosi recall
  Mau na teście z 0.673 do 0.760 i macro-F1 z 0.877 do 0.889, średnio bez szkody
  dla innych ras (recall pozostałych ras 0.909 wobec 0.908).
- **Niepewność:** zysk względem `oversample` waha się między seedami od −0.033
  do +0.167. Cztery najlepsze metody mieszczą się w jednym zdjęciu testowym, więc
  test nie wskaże najlepszej z nich.
- **Wybór:** text-to-image (`m2-base`). Jest w czołowej grupie, nie wymaga zdjęć
  ani masek i nie kosztuje Bengala. Z metod opartych na zdjęciach najbezpieczniejszy
  dla innych ras jest IP-Adapter 0.3.
- **Do poprawy przed użyciem:** odfiltrować wadliwe obrazy (złe futro,
  zdeformowane koty) i potwierdzić zysk na większym zbiorze testowym oraz
  kilku zakresach seedów generowania.
- **Odrzucić outpainting** w tym zadaniu.

**Ograniczenia:**
- jeden zakres seedów generowania na pulę;
- seedy zmieniają tylko trening, nie zdjęcia;
- zdjęcia walidacyjne były używane wiele razy, więc wyniki walidacji wybranych
  przebiegów są optymistyczne;
- błędy liczone na oko;
- trzy różne GPU (RTX 4060 Ti, T4, RTX 4070 Ti SUPER), co przesuwa średnie o
  około 0.01 (zmierzone dla `augment`), ale według wszystkiego, co widać, nie
  zmienia wniosków.

## 8. Odtworzenie wyników

```bash
uv sync --locked
uv run synth-data                       # Oxford-IIIT Pet
# generowanie i trening: komendy z każdej sekcji EXPERIMENTS.md, np.
uv run synth-generate --name m2-base --prompt "..."   # 4 prompty z sekcji Meeting 2
uv run synth-train --name m2-base --method synthetic --pool m2-base
uv run synth-test --run m2-base
uv run python evidence/m5_report.py     # tabele i wykresy porównania końcowego
```
