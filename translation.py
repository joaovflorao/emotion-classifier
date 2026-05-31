from argostranslate import package
from argostranslate import translate

LANG_ORIGINS = {"en", "pt"}
LANG_DESTINATIONS = {"en", "pt"}


def get_available_packages_list() -> list:
    package.update_package_index()
    available_packages = package.get_available_packages()
    return [
        pkg for pkg in available_packages
        if pkg.from_code in LANG_ORIGINS
        and pkg.to_code in LANG_DESTINATIONS
    ]


def install_packages() -> None:
    available_packages = get_available_packages_list()
    for pkg in available_packages:
        print(f"Instalando {pkg}")
        download_path = pkg.download()
        package.install_from_path(download_path)


if __name__ == "__main__":
    install_packages()
