"""Setup script for medical-vs-nonmedical-classifier."""

from setuptools import find_packages, setup

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="medical-vs-nonmedical-classifier",
    version="0.1.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="A classifier to distinguish between medical and non-medical text",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/<username>/medical-vs-nonmedical-classifier",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Text Processing :: Linguistic",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "black>=22.0.0",
            "isort>=5.10.0",
            "flake8>=4.0.0",
            "pre-commit>=2.17.0",
            "pytest>=7.0.0",
            "pytest-cov>=3.0.0",
        ],
    },
)
