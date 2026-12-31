# Capabilities and performance

The numbers on this page are from the [paper](https://besjournals.onlinelibrary.wiley.com/doi/10.1111/2041-210x.70332).
To check or compare them, use the same data and splits: the [RAPID Test Dataset](https://doi.org/10.18419/DARUS-5958).

## Species and scenarios

RAPID works on animals with a visible coat pattern. It was tested on:

| Species | Dataset |
|---|---|
| Plains and Grevy's zebra | [StripeSpotter](https://dl.acm.org/doi/abs/10.1145/1991996.1992002) |
| Amur tiger | [ATRW](https://arxiv.org/abs/1906.05586) |
| Holstein Friesian cattle | [AerialCattle](https://openaccess.thecvf.com/content_ICCV_2017_workshops/w41/html/Andrew_Visual_Localisation_and_ICCV_2017_paper.html) |
| Masai giraffe and plains zebra | [GiraffeZebraID](https://aaai.org/papers/15245-15245-animal-population-censusing-at-scale-with-citizen-science-and-photographic-identification/) |
| Grevy's zebra | [ZebraStereoID](https://doi.org/10.18419/DARUS-5957) |
| Jaguar | [JaguarID](https://doi.org/10.18419/DARUS-5954) |

RAPID may work for your species if you can tell individuals apart by eye from their pattern. Try it on images whose
labels you know: the accuracy in `summary.txt` and the [review](review.md) show quickly whether it works.

## Accuracy

Top-1 accuracy: the share of queries whose prediction is the right animal, measured on queries with known IDs.

| Dataset | Top-1 accuracy |
|---|---|
| StripeSpotter | 99 % |
| ATRW | 95 % |
| AerialCattle | 99 % |
| GiraffeZebraID | 89 % |
| ZebraStereoID | 80 % |
| JaguarID | 93 % |

## Speed

Queries per second (FPS), from loading the cropped image to the prediction and its confidence score, on the CPU only.

| Hardware | Speed |
|---|---|
| PC: Dell Precision 3630 Tower, Intel Xeon E-2174G at 3.80 GHz, 8 cores, 63 GB RAM | ~60 FPS |
| Laptop: ASUS VivoBook X513UA, AMD Ryzen 7 5700U, 16 cores, 16 GB RAM | ~50 FPS |
| Edge device: Texas Instruments SK-TDA4VM, ARM Cortex-A72, 2 cores, 2.25 GB RAM | ~12 FPS |

Building the database takes extra time, once per database. A [saved database](run-and-results.md#the-saved-database)
skips it.
