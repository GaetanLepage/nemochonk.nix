{
  fetchPypi,
  mistral-common,
}:
mistral-common.overridePythonAttrs {
  version = "2.0.0rc1";
  src = fetchPypi {
    pname = "mistral_common";
    version = "2.0.0rc1";
    hash = "sha256-DfURr3fXWSmkOIsnYitju78xYoDXuszyLPH7yLyQN9s=";
  };
  pythonRelaxDeps = true;
  doCheck = false;
}
