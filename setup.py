# setup.py (not pyproject) because nuplan-devkit pins setuptools==59.5.0,
# which predates PEP 621 support.
import setuptools

setuptools.setup(
    name="edgediffus",
    version="0.1.0",
    description="Safety-preserving few-step, low-bit diffusion planning",
    packages=setuptools.find_packages(include=["edgediffus", "edgediffus.*"]),
    package_data={"edgediffus": ["nuplan_cfg/*.yaml", "nuplan_cfg/*/*.yaml"]},
    include_package_data=True,
    python_requires=">=3.9",
)
