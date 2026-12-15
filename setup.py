from setuptools import find_packages, setup

setup(
    name="MetPlot",
    version="0.2.0a2",
    author="Mohameme7",
    author_email="mohameme7@gmail.com",
    description="Meteorological plotting and NWP/satellite downloading toolkit",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/mohameme7/metplot",
    packages=find_packages(include=["MetPlot", "MetPlot.*"]),
    include_package_data=True,
    install_requires=[
        "beautifulsoup4>=4.12",
        "cfgrib>=0.9.10",
        "httpx>=0.27",
        "matplotlib>=3.8",
        "netCDF4>=1.6",
        "numpy>=1.26",
        "pandas>=2.1",
        "Pillow>=10.0",
        "requests>=2.31",
        "scipy>=1.12",
        "xarray>=2024.1",
    ],
    extras_require={
        "gui": [
            "customtkinter>=5.2",
            "nicegui>=3.16,<4",
            "opencv-python-headless>=4.9",
            "psutil>=5.9",
            "pywebview==5.4",
        ],
    },
    python_requires=">=3.12",
    license="MIT",
    classifiers=[
        "Programming Language :: Python :: 3.12",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Atmospheric Science",
        "Development Status :: 3 - Alpha",
    ],
    package_data={
        "MetPlot.wgrib": ["*.dll", "*.exe", "wgrib2"],
        "MetPlot.Variables": ["*/*.json", "*/*.txt", "*/*/*.json", "*/*/*.txt"],
    },
)
