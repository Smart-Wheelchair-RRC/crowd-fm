from setuptools import setup, find_packages

setup(
    name="flownav",
    version="0.1",
    packages=find_packages(include=["flownav", "flownav.*"]),
    install_requires=[],
)
