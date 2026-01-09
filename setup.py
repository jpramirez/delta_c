"""Setup script for Delta C Cosmology package"""

from setuptools import setup, find_packages

with open("GITHUB_README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="delta-c-cosmology",
    version="1.0.0",
    author="JP Ramirez",
    author_email="jp@epiphyte.corp",
    description="Four-Model Cosmological Analysis Framework for Type Ia Supernovae",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/jpramirez/delta_c",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Astronomy",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "delta-c-server=app:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["templates/*.html", "static/css/*.css", "static/js/*.js"],
    },
)