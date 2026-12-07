# Données Tecator

Deux fichiers, 215 échantillons de viande finement hachée (une ligne par
échantillon, même ordre dans les deux fichiers) :

* `tecator_endpoints.csv` : teneurs en eau, gras et protéines, en pour cent,
  déterminées par chimie analytique (colonnes `water`, `fat`, `protein`) ;
* `tecator_absorbance.csv` : spectre d'absorbance en proche infrarouge,
  100 canaux entre 850 et 1050 nm (colonnes `channel_001` à `channel_100`).

## Origine

Jeu de données « Tecator » de l'archive StatLib
(http://lib.stat.cmu.edu/datasets/tecator). Les fichiers ont été extraits
de l'objet `tecator` du paquet R `caret` (matrices `endpoints` et `absorp`),
qui contient les 215 échantillons des ensembles d'apprentissage, de
contrôle et de test, sans les 25 échantillons d'extrapolation.

## Note de permission (à conserver avec les données)

> These data are recorded on a Tecator Infratec Food and Feed Analyzer
> working in the wavelength range 850 - 1050 nm by the Near Infrared
> Transmission (NIT) principle. Each sample contains finely chopped pure
> meat with different moisture, fat and protein contents.
>
> If results from these data are used in a publication we want you to
> mention the instrument and company name (Tecator) in the publication. In
> addition, please send a preprint of your article to Karin Thente, Tecator
> AB, Box 70, S-263 21 Hoganas, Sweden.
>
> The data are available in the public domain with no responsibility from
> the original data source. The data can be redistributed as long as this
> permission note is attached.

Les teneurs sont arrondies au dixième de point : il y a donc des ex æquo
(128, 145 et 83 valeurs distinctes pour l'eau, le gras et les protéines).
