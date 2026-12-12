"""Own capability discovery, immutable copies and framework configuration files."""

from __future__ import annotations

import ast
import hashlib
import os
import re
import shutil
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import yaml
from exmekh_lib.config.capabilities import CAPABILITY_FORMAT
from exmekh_lib.config.runtime import RUNTIME
from exmekh_lib.core.agents.deep_skill.metadata import (
    DeepSkillMetadataParser,
    select_inherited_tools,
)
from exmekh_lib.core.agents.node import DefaultCapabilities, ToolHooks

from exmekh_agent.config import config
from exmekh_agent.config.agents import DEFAULTS as AGENT_DEFAULTS
from exmekh_agent.config.catalogs import message as app_text
from exmekh_agent.config.catalogs import presentation_settings
from exmekh_agent.config.paths import BUNDLED_CAPABILITIES_DIR
from exmekh_agent.config.storage import DEFAULTS as STORAGE_DEFAULTS
from exmekh_agent.exmekh_bridge.resources import load_prompt
from exmekh_agent.state.agent_design import AgentDesign, AgentProfile, DesignNode
from exmekh_agent.utils.markdown import markdown_parts as markdown_parts

BOARD_DEFAULTS = presentation_settings("agent_board")

RUNTIME_TOOLS = RUNTIME.runtime_tool_names


@dataclass(frozen=True)
class CompiledAgentDesign:
    """Public access to a generated design without exposing its file layout."""

    _directory: Path

    def capabilities_for(self, node_id: str) -> Path:
        return self._directory / node_id / "capabilities"

    def default_names_for(self, node_id: str) -> list[str]:
        return (
            (self._directory / node_id / "defaults.txt")
            .read_text(encoding="utf-8")
            .splitlines()
        )


@dataclass(frozen=True)
class CapabilityEditorValues:
    description: str
    instructions: str


@dataclass(frozen=True)
class CapabilityRefresh:
    design: AgentDesign
    catalog: list[DesignNode]


class CapabilityRepository:
    def __init__(self, data_dir: Path | None = None) -> None:
        self._data_dir = data_dir or config.data_dir
        self._library_path = DefaultCapabilities().capabilities_path

    @property
    def reusable_directory(self) -> Path:
        return self._data_dir / STORAGE_DEFAULTS["capability_cache_directory"]

    @property
    def generated_directory(self) -> Path:
        return self._data_dir / "agent-designs"

    def default_capabilities_for(
        self, root_name: str, paths: list[Path], tool_hooks: dict[str, ToolHooks]
    ) -> DefaultCapabilities:
        """Include the bundled root only when external folders do not define it."""
        external_root = any(
            path.resolve() != self._library_path.resolve()
            and (path / CAPABILITY_FORMAT.hds_folder / f"{root_name}.md").is_file()
            for path in paths
        )
        return DefaultCapabilities(
            include=[] if external_root else [AGENT_DEFAULTS["name_hds"]],
            tool_hooks=tool_hooks,
        )

    @staticmethod
    def folder_reference(path: str) -> str:
        """Resolve a capabilities folder, accepting its parent project folder."""
        folder = Path(path).expanduser().resolve()
        if folder.name != CAPABILITY_FORMAT.root_folder:
            folder = folder / CAPABILITY_FORMAT.root_folder
        if not folder.is_dir():
            raise ValueError(
                app_text(
                    "agents.capability_editor.invalid_folder_reference",
                    name=CAPABILITY_FORMAT.root_folder,
                )
            )
        return str(folder)

    def catalog(self, paths: list[str] | None = None) -> list[DesignNode]:
        roots = [
            self._library_path,
            BUNDLED_CAPABILITIES_DIR,
        ]
        roots.extend(Path(path).expanduser() for path in paths or [] if path)
        roots.append(self.reusable_directory)
        catalog: dict[tuple[str, str], DesignNode] = {}
        for root in roots:
            for kind, folder in (
                ("hds", "hds"),
                ("skill", "deep-skill"),
                ("tool", "tools"),
            ):
                for entry in sorted((root / folder).glob("*")):
                    source = entry / "main.py" if kind == "tool" else entry
                    if source.suffix not in {".py", ".md"} or not source.is_file():
                        continue
                    content = source.read_text(encoding="utf-8")
                    literal = (
                        self._tool_name_literal(content) if kind == "tool" else None
                    )
                    name = literal.value if literal is not None else entry.stem
                    catalog.setdefault(
                        (kind, name),
                        DesignNode(
                            kind=kind,
                            name=name,
                            source=str(source),
                            content=content,
                        ),
                    )
        for name in sorted(RUNTIME_TOOLS):
            catalog[("tool", name)] = DesignNode(kind="tool", name=name)
        return list(catalog.values())

    def default_design(
        self, profile: AgentProfile = "generic", paths: list[str] | None = None
    ) -> AgentDesign:
        catalog = self.catalog(paths)
        root = DesignNode(
            kind="hds",
            name=AGENT_DEFAULTS["root_name"],
            content=load_prompt(f"profile_{profile}"),
            x=BOARD_DEFAULTS["root_x"],
            y=BOARD_DEFAULTS["root_y"],
        )
        design = AgentDesign(
            nodes=[root], root_id=root.id, capability_paths=paths or []
        )
        harness = DefaultCapabilities().selected_names - {
            RUNTIME.exit_tool_name,
            RUNTIME.bash_tool_name,
            RUNTIME.sub_agent_tool_name,
        }
        dependencies = set()
        for item in catalog:
            if item.kind == "skill" and item.name in harness:
                dependencies.update(name for _, name in self._declared_dependencies(item))
        selected = sorted(harness - dependencies)
        if profile in AGENT_DEFAULTS["coding_profiles"]:
            selected.append(AGENT_DEFAULTS["shell_tool"])
        for index, name in enumerate(selected):
            item = next(
                node for node in catalog if node.name == name and node.kind != "hds"
            ).model_copy(deep=True)
            item.x, item.y = (
                BOARD_DEFAULTS["profile_node_x"],
                BOARD_DEFAULTS["profile_node_y"]
                + index * BOARD_DEFAULTS["profile_node_vertical_gap"],
            )
            design.add_positioned_node(item, root.id)
        if profile in AGENT_DEFAULTS["coding_profiles"]:
            child = next(
                node
                for node in catalog
                if node.name == AGENT_DEFAULTS["coding_capability"]
            ).model_copy(deep=True)
            child.x, child.y = (
                BOARD_DEFAULTS["sub_agent_x"],
                BOARD_DEFAULTS["sub_agent_y"],
            )
            design.add_positioned_node(child, root.id)
        design = self.expand_skill_connections(design)
        if child := design.capability("hds", AGENT_DEFAULTS["coding_capability"]):
            tool_names = [
                name
                for kind, name in self._declared_dependencies(child)
                if kind == "tool" and name in harness
            ]
            for name in [AGENT_DEFAULTS["shell_tool"], *tool_names]:
                tool = design.capability("tool", name)
                if tool and set(DefaultCapabilities.catalog[name].dependencies).issubset(
                    tool_names
                ):
                    design.connect(child.id, tool.id)
        return design

    def refresh_from_disk(
        self,
        design: AgentDesign,
        current_catalog: list[DesignNode],
        local_copies: set[str],
    ) -> CapabilityRefresh | None:
        """Reload definitions, excluding local copies removed by an undo operation."""
        visible_sources = {item.source for item in current_catalog}
        hidden_sources = local_copies - visible_sources
        catalog = [
            item
            for item in self.catalog(design.capability_paths)
            if item.source not in hidden_sources
        ]
        if self._catalog_definitions(catalog) == self._catalog_definitions(
            current_catalog
        ):
            return None
        return CapabilityRefresh(self.refresh_design(design, catalog), catalog)

    @staticmethod
    def _catalog_definitions(
        catalog: list[DesignNode],
    ) -> set[tuple[str, str, str, str]]:
        return {(item.kind, item.name, item.source, item.content) for item in catalog}

    def refresh_design(
        self, design: AgentDesign, catalog: list[DesignNode]
    ) -> AgentDesign:
        """Refresh source files and dependency changes while retaining board edits."""
        updated = design.model_copy(deep=True)
        sources = {(item.kind, item.source): item for item in catalog if item.source}
        available = {(item.kind, item.name): item for item in catalog}
        available.update({(item.kind, item.name): item for item in updated.nodes})
        removed_dependencies: list[tuple[str, set[tuple[str, str]]]] = []
        for node in list(updated.nodes):
            source = sources.get((node.kind, node.source))
            if source is None or source.content == node.content:
                continue
            previous = (
                set(self._declared_dependencies(node)) if node.kind == "skill" else set()
            )
            node.content = source.content
            if node.kind != "skill":
                continue
            dependencies = self._declared_dependencies(node)
            additions = [item for item in dependencies if item not in previous]
            children = self._connect_dependencies(updated, available, node, additions)
            self._expand_dependencies(updated, available, children)
            removed_dependencies.append((node.id, previous - set(dependencies)))
        for parent_id, obsolete in removed_dependencies:
            if updated.has_node(parent_id):
                updated.remove_dependencies(parent_id, obsolete)
        updated.validate_graph()
        return updated

    def expand_skill_connections(self, design: AgentDesign) -> AgentDesign:
        """Migrate implicit YAML dependencies once, preserving later board edits."""
        expanded = design.model_copy(deep=True)
        expanded.consolidate_capabilities()
        if not expanded.skill_connections_explicit:
            catalog = {
                (item.kind, item.name): item
                for item in self.catalog(design.capability_paths)
            }
            catalog.update({(item.kind, item.name): item for item in expanded.nodes})
            self._expand_dependencies(
                expanded,
                catalog,
                [item for item in expanded.nodes if item.kind == "skill"],
            )
            expanded.skill_connections_explicit = True
        expanded.validate_graph()
        return expanded

    def add_to_design(
        self,
        design: AgentDesign,
        capability: DesignNode,
        parent_id: str,
        catalog: list[DesignNode],
    ) -> AgentDesign:
        """Add a capability with visible dependencies, reusing shared cards atomically."""
        updated = design.model_copy(deep=True)
        node = updated.capability(capability.kind, capability.name)
        if node is None:
            node = capability.model_copy(deep=True, update={"id": uuid4().hex})
            updated.add_positioned_node(node, parent_id)
            if node.kind == "skill":
                available = {(item.kind, item.name): item for item in catalog}
                available.update(
                    {(item.kind, item.name): item for item in updated.nodes}
                )
                self._expand_dependencies(updated, available, [node])
        else:
            updated.connect(parent_id, node.id)
        return updated

    def _expand_dependencies(
        self,
        design: AgentDesign,
        catalog: dict[tuple[str, str], DesignNode],
        skills: list[DesignNode],
    ) -> None:
        pending = deque(skills)
        while pending:
            skill = pending.popleft()
            children = self._connect_dependencies(
                design, catalog, skill, self._declared_dependencies(skill)
            )
            pending.extend(children)

    @staticmethod
    def _declared_dependencies(capability: DesignNode) -> list[tuple[str, str]]:
        metadata, _ = markdown_parts(capability.content)
        dependencies = []
        for kind, key in (
            ("skill", "sub-skills"),
            ("tool", "sub-tools"),
            ("skill", "optional-sub-skills"),
            ("tool", "optional-sub-tools"),
        ):
            names = metadata.get(key)
            if names is None:
                continue
            if not isinstance(names, list) or any(
                not isinstance(name, str) for name in names
            ):
                raise ValueError(
                    app_text(
                        "errors_capabilities.capability_repository.must_be_a_list_of_capability_names",
                        value_1=key,
                    )
                )
            dependencies.extend((kind, name) for name in names)
        return dependencies

    @staticmethod
    def _connect_dependencies(
        design: AgentDesign,
        catalog: dict[tuple[str, str], DesignNode],
        skill: DesignNode,
        dependencies: list[tuple[str, str]],
    ) -> list[DesignNode]:
        child_skills = []
        for index, (kind, name) in enumerate(dependencies):
            child = design.capability(kind, name)
            if child is None:
                source = catalog.get((kind, name))
                if source is None:
                    metadata, _ = markdown_parts(skill.content)
                    key = (
                        "optional-sub-skills"
                        if kind == "skill"
                        else "optional-sub-tools"
                    )
                    required_key = "sub-skills" if kind == "skill" else "sub-tools"
                    if name in metadata.get(key, []) and name not in metadata.get(
                        required_key, []
                    ):
                        continue
                    raise ValueError(
                        app_text(
                            "errors_capabilities.capability_repository.missing_capability_required_by",
                            value_1=skill.name,
                            value_2=name,
                        )
                    )
                child = source.model_copy(
                    deep=True,
                    update={
                        "id": uuid4().hex,
                        "x": skill.x + BOARD_DEFAULTS["skill_child_x_offset"],
                        "y": skill.y
                        + index * BOARD_DEFAULTS["skill_child_vertical_gap"],
                    },
                )
                design.add_positioned_node(child, skill.id)
                if child.kind == "skill":
                    child_skills.append(child)
            else:
                design.connect(skill.id, child.id)
        return child_skills

    def editable_values(self, node: DesignNode) -> CapabilityEditorValues:
        metadata, instructions = markdown_parts(node.content)
        return CapabilityEditorValues(
            str(metadata.get("description", node.name)), instructions
        )

    def copy_for_design(
        self,
        design: AgentDesign,
        node_id: str,
        name: str,
        description: str,
        instructions: str,
    ) -> DesignNode:
        """Edit prose while deriving dependency metadata from board connections."""
        if not description.strip():
            raise ValueError(
                app_text(
                    "errors_capabilities.capability_repository.enter_a_capability_description"
                )
            )
        node = design.node(node_id)
        metadata, _ = markdown_parts(node.content)
        metadata["description"] = description.strip()
        content = self._connected_markdown(design, node, metadata, instructions)
        return self.copy_capability(node, name, content)

    @staticmethod
    def _connected_markdown(
        design: AgentDesign, node: DesignNode, metadata: dict, instructions: str
    ) -> str:
        metadata = dict(metadata)
        metadata.pop("optional-sub-skills", None)
        metadata.pop("optional-sub-tools", None)
        metadata["sub-skills"] = [
            item.name for item in design.children(node.id, kind="skill")
        ]
        metadata["sub-tools"] = [
            item.name
            for item in design.children(node.id, kind="tool")
            if node.kind == "skill" or item.name not in RUNTIME_TOOLS
        ]
        metadata.setdefault("description", node.name)
        if node.kind == "hds":
            metadata["exit-tool"] = "exit_agent"
        return (
            "---\n"
            + yaml.safe_dump(metadata, sort_keys=False)
            + "---\n"
            + instructions.strip()
            + "\n"
        )

    def copy_capability(self, node: DesignNode, name: str, content: str) -> DesignNode:
        """Copy and rename a resource; never write into the library or source path."""
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) or name == node.name:
            raise ValueError(
                app_text(
                    "errors_capabilities.capability_repository.choose_a_new_capability_name_using_letters_numbers_or"
                )
            )
        root = self.reusable_directory
        folder = {"hds": "hds", "skill": "deep-skill", "tool": "tools"}[node.kind]
        destination = root / folder / name
        if node.kind != "tool":
            destination = destination.with_suffix(".md")
        if destination.exists() or any(
            item.kind == node.kind and item.name == name for item in self.catalog()
        ):
            raise ValueError(
                app_text(
                    "errors_capabilities.capability_repository.a_capability_with_this_name_already_exists"
                )
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            with TemporaryDirectory(dir=root, prefix=".copy-") as directory:
                staged = Path(directory) / destination.name
                if node.kind == "tool":
                    if node.name in RUNTIME_TOOLS:
                        raise ValueError(
                            app_text(
                                "errors_capabilities.capability_repository.runtime_tools_are_configured_by_connections_their_implementation"
                            )
                        )
                    content = self._rename_tool(content, name)
                    shutil.copytree(
                        Path(node.source).parent,
                        staged,
                        ignore=shutil.ignore_patterns("__pycache__"),
                    )
                    (staged / "main.py").write_text(content, encoding="utf-8")
                    staged.rename(destination)
                    destination = destination / "main.py"
                else:
                    metadata, body = markdown_parts(content)
                    metadata.setdefault("description", name)
                    if node.kind == "hds":
                        metadata.setdefault("exit-tool", "exit_agent")
                    content = (
                        "---\n"
                        + yaml.safe_dump(metadata, sort_keys=False)
                        + "---\n"
                        + body
                        + "\n"
                    )
                    staged.write_text(content, encoding="utf-8")
                    # An exclusive hard link publishes a fully written file.
                    os.link(staged, destination)
        except OSError as error:
            if destination.exists():
                raise ValueError(
                    app_text(
                        "errors_capabilities.capability_repository.a_capability_with_this_name_already_exists"
                    )
                ) from error
            raise
        return node.model_copy(
            update={"name": name, "source": str(destination), "content": content},
            deep=True,
        )

    def compile(self, design: AgentDesign) -> CompiledAgentDesign:
        """Generate a versioned capabilities folder per HDS from a validated design."""
        design = self.expand_skill_connections(design)
        design.validate_connected()
        self.generated_directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(
            dir=self.generated_directory, prefix=".compile-"
        ) as directory:
            staged = Path(directory) / "design"
            for hds in [node for node in design.nodes if node.kind == "hds"]:
                folder = staged / hds.id / "capabilities"
                for kind in ("hds", "deep-skill", "tools", "exit-tool"):
                    (folder / kind).mkdir(parents=True, exist_ok=True)
                selected = [
                    node for node in design.children(hds.id) if node.kind != "hds"
                ]
                self._write_hds(folder, hds, design)
                included = self._write_dependencies(folder, selected, design)
                if design.children(hds.id, kind="hds"):
                    included.add("call_sub_agent")
                (folder.parent / "defaults.txt").write_text(
                    "\n".join(sorted(included)), encoding="utf-8"
                )
            # Include supporting tool files, not just the designer's entry points.
            digest = hashlib.sha256()
            for item in sorted(staged.rglob("*")):
                relative = item.relative_to(staged).as_posix().encode()
                digest.update(len(relative).to_bytes(8, "big"))
                digest.update(relative)
                digest.update(item.stat().st_mode.to_bytes(4, "big"))
                if item.is_file():
                    with item.open("rb") as source:
                        digest.update(hashlib.file_digest(source, "sha256").digest())
            version = self.generated_directory / digest.hexdigest()
            try:
                staged.rename(version)
            except OSError:
                if not version.is_dir():
                    raise
        return CompiledAgentDesign(version)

    def _is_bundled(self, node: DesignNode) -> bool:
        if node.name in RUNTIME_TOOLS and not node.source:
            return True
        return node.name in DefaultCapabilities.catalog and Path(
            node.source
        ).is_relative_to(self._library_path)

    def dependency_warnings(self, design: AgentDesign) -> list[str]:
        """Check dependencies in each execution scope, including nested skills."""
        warnings: dict[str, None] = {}
        parser = DeepSkillMetadataParser()

        def check_scope(
            parent: DesignNode, parent_tools: dict[str, DesignNode]
        ) -> None:
            tools = {
                tool.name: tool for tool in design.children(parent.id, kind="tool")
            }
            if parent.kind == "skill":
                metadata, _ = markdown_parts(parent.content)
                try:
                    rule = parser.parse_parent_tools(metadata)
                except (TypeError, ValueError):
                    rule = False
                for name in select_inherited_tools(parent_tools, rule):
                    tools.setdefault(name, parent_tools[name])
            for tool in tools.values():
                entry = DefaultCapabilities.catalog.get(tool.name)
                if entry is None or (tool.source and not self._is_bundled(tool)):
                    continue
                missing = set(entry.dependencies) - tools.keys()
                if missing:
                    warnings[
                        app_text(
                            "agents.agent_designer.missing_dependencies",
                            parent=parent.name,
                            tool=tool.name,
                            dependencies=", ".join(sorted(missing)),
                        )
                    ] = None
            for skill in design.children(parent.id, kind="skill"):
                check_scope(skill, tools)

        for node in design.nodes:
            if node.kind == "hds":
                check_scope(node, {})
        return list(warnings)

    def _write_hds(self, folder: Path, hds: DesignNode, design: AgentDesign) -> None:
        metadata, body = markdown_parts(hds.content)
        (folder / "hds" / f"{hds.name}.md").write_text(
            self._connected_markdown(design, hds, metadata, body), encoding="utf-8"
        )

    def _write_dependencies(
        self, folder: Path, selected: list[DesignNode], design: AgentDesign
    ) -> set[str]:
        processed: set[str] = set()
        pending = list(selected)
        included = {"exit_agent"}
        while pending:
            item = pending.pop()
            if item.id in processed:
                continue
            processed.add(item.id)
            if item.kind == "skill":
                metadata, body = markdown_parts(item.content)
                (folder / "deep-skill" / f"{item.name}.md").write_text(
                    self._connected_markdown(design, item, metadata, body),
                    encoding="utf-8",
                )
                pending.extend(design.children(item.id))
            elif self._is_bundled(item):
                included.add(item.name)
            else:
                shutil.copytree(
                    Path(item.source).parent,
                    folder / "tools" / item.name,
                    ignore=shutil.ignore_patterns("__pycache__"),
                )
        return included

    @staticmethod
    def _tool_name_literal(content: str) -> ast.Constant | None:
        """Read a declared tool name without importing or executing user code."""
        for node in ast.walk(ast.parse(content)):
            if not isinstance(node, ast.Call):
                continue
            if ast.unparse(node.func).rsplit(".", 1)[-1] != "deep_tool":
                continue
            for keyword in node.keywords:
                if (
                    keyword.arg == "name"
                    and isinstance(keyword.value, ast.Constant)
                    and isinstance(keyword.value.value, str)
                ):
                    return keyword.value
        return None

    @classmethod
    def _rename_tool(cls, content: str, name: str) -> str:
        literal = cls._tool_name_literal(content)
        if literal is None:
            # Without an explicit name, ExMekh-Lib uses the copied folder name.
            return content
        lines = content.encode("utf-8").splitlines(keepends=True)
        start = (
            sum(len(line) for line in lines[: literal.lineno - 1]) + literal.col_offset
        )
        end = (
            sum(len(line) for line in lines[: literal.end_lineno - 1])
            + literal.end_col_offset
        )
        encoded = content.encode("utf-8")
        return (encoded[:start] + repr(name).encode("utf-8") + encoded[end:]).decode(
            "utf-8"
        )
