// Traduction d'affichage des 10 classes EuroSAT (les noms renvoyes par l'API
// restent ceux du dataset, en anglais).
export const CLASS_LABELS_FR = {
  AnnualCrop: 'Cultures annuelles',
  Forest: 'Forêt',
  HerbaceousVegetation: 'Végétation herbacée',
  Highway: 'Route / autoroute',
  Industrial: 'Zone industrielle',
  Pasture: 'Pâturage',
  PermanentCrop: 'Cultures permanentes',
  Residential: 'Zone résidentielle',
  River: 'Rivière',
  SeaLake: 'Mer / lac',
}

export const labelFr = (name) => CLASS_LABELS_FR[name] ?? name
