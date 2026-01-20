from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="distool",
    version="0.1.0",
    author="Percep3",
    author_email="",
    description="A tool for knowledge distillation from large language models to smaller ones",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Percep3/Distool",
    packages=find_packages(exclude=["env", "env.*"]),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.10",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "black>=23.0.0",
            "isort>=5.12.0",
            "flake8>=6.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "distool=main:main",
        ],
    },
    keywords="llm distillation knowledge-distillation transformers machine-learning",
    project_urls={
        "Bug Reports": "https://github.com/Percep3/Distool/issues",
        "Source": "https://github.com/Percep3/Distool",
    },
)
