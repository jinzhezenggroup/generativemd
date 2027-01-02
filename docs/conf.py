"""Sphinx configuration for GenerativeMD user & API documentation."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

from docutils import nodes
from docutils.parsers.rst import directives
from docutils.statemachine import StringList
from sphinx.util.docutils import SphinxDirective

ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from generativemd.catalog import (
    catalog_substitutions,
    discover_module_api_members,
    generate_potential_docs,
    render_catalog_markdown,
)

if TYPE_CHECKING:
    from sphinx.application import Sphinx

project = "GenerativeMD"
author = "GenerativeMD Contributors"
copyright = "2026, GenerativeMD Contributors"
release = "0.2.1"
language = "en"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx_book_theme",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}
root_doc = "index"

exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
]

html_theme = "sphinx_book_theme"
html_title = "GenerativeMD Documentation"
html_baseurl = "https://md.jinzhezeng.group/en/latest/"
html_logo = "../assets/generativemd-logo.svg"
html_favicon = "../assets/generativemd-icon.svg"
html_static_path = ["_static"]
html_js_files = ["mobile-toggle-fix.js"]
html_theme_options = {
    "logo": {
        "image_light": "../assets/generativemd-logo.svg",
        "image_dark": "../assets/generativemd-logo-dark.svg",
        "alt_text": "GenerativeMD - Home",
    },
    "repository_url": "https://github.com/jinzhezenggroup/generativemd",
    "repository_branch": "main",
    "path_to_docs": "docs",
    "use_repository_button": True,
    "use_issues_button": True,
    "use_edit_page_button": True,
    "show_toc_level": 2,
    "navigation_with_keys": False,
}

myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "fieldlist",
    "substitution",
]
myst_substitutions = catalog_substitutions()
myst_heading_anchors = 3

autodoc_member_order = "bysource"
autodoc_preserve_defaults = True
autodoc_typehints = "description"
# Render Napoleon `Attributes:` blocks as `:ivar:` fields so dataclass fields
# documented both in class docstrings and via `:undoc-members:` do not collide.
napoleon_use_ivar = True
autodoc_mock_imports = [
    "torch",
    "jax",
    "flax",
    "generativeqc",
    "generative_compiler",
    "mace",
    "sevenn",
    "orb_models",
    "deepmd",
    "scipy",
]


class GmdCatalogDirective(SphinxDirective):
    """Live-introspected supported-methods table directive (`{gmd-catalog} <section>`)."""

    required_arguments = 0
    optional_arguments = 1
    option_spec = {  # noqa: RUF012 - docutils Directive overrides mutable option_spec
        "lang": directives.unchanged,
    }

    def run(self) -> list[nodes.Node]:
        section = self.arguments[0].strip() if self.arguments else "all"
        lang = str(self.options.get("lang", "en")).strip()
        md_text = render_catalog_markdown(section, lang=lang)
        if hasattr(self, "parse_text_to_nodes"):
            return list(self.parse_text_to_nodes(md_text))
        container = nodes.Element()
        self.state.nested_parse(
            StringList(md_text.splitlines(), source="generativemd.catalog"),
            self.content_offset,
            container,
        )
        return list(container.children)


class GmdAutoModuleDirective(SphinxDirective):
    """Live-introspected ``automodule`` directive (``{gmd-automodule} <module>``).

    Resolves the module's public symbols via :func:`generativemd.catalog.discover_module_api_members`
    (preferring ``__all__`` and falling back to AST-discovered public definitions) so
    ``docs/reference/python-api.md`` never drifts when public APIs are added.
    """

    required_arguments = 1
    optional_arguments = 0
    option_spec = {  # noqa: RUF012 - docutils Directive overrides mutable option_spec
        "undoc-members": directives.flag,
        "exclude-members": directives.unchanged,
    }

    def run(self) -> list[nodes.Node]:
        mod_name = self.arguments[0].strip()
        excluded = {
            x.strip()
            for x in str(self.options.get("exclude-members", "")).split(",")
            if x.strip()
        }
        members = [
            m for m in discover_module_api_members(mod_name) if m not in excluded
        ]
        rst_lines = [
            "```{eval-rst}",
            f".. automodule:: {mod_name}",
            f"   :members: {', '.join(members)}",
        ]
        if "undoc-members" in self.options:
            rst_lines.append("   :undoc-members:")
        rst_lines.append("```")
        md_text = "\n".join(rst_lines)
        if hasattr(self, "parse_text_to_nodes"):
            return list(self.parse_text_to_nodes(md_text))
        container = nodes.Element()
        self.state.nested_parse(
            StringList(md_text.splitlines(), source="generativemd.catalog"),
            self.content_offset,
            container,
        )
        return list(container.children)


def _generate_per_potential_docs(app: Sphinx, _config: object) -> None:
    """Auto-generate one Sphinx page per potential from code before doc collection."""
    generate_potential_docs(Path(app.srcdir) / "potentials")


def setup(app: Sphinx) -> dict[str, object]:
    app.connect("config-inited", _generate_per_potential_docs)
    app.add_directive("gmd-catalog", GmdCatalogDirective)
    app.add_directive("gmd-automodule", GmdAutoModuleDirective)
    return {"version": release, "parallel_read_safe": True, "parallel_write_safe": True}
