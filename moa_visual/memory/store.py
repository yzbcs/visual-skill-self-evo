"""
Memory Store - 视觉推理技能存储
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Any

from .schema import (
    PlanTemplate,
    ProceduralSkill,
    FailureGuard,
    RepairOperator,
    VisualReasoningSkill,
)


class MemoryStore:
    """技能记忆存储（基于JSON文件，按benchmark分离）"""

    _instances: Dict[str, "MemoryStore"] = {}

    @classmethod
    def get_instance(cls, store_dir: str = None, benchmark: str = None) -> "MemoryStore":
        """获取单例实例

        Args:
            store_dir: 存储根目录，默认是 data/skill_memory
            benchmark: benchmark名称，用于按目录分离
        """
        # 构建实例key
        if benchmark:
            key = benchmark
            if store_dir is None:
                store_dir = Path(__file__).parent.parent.parent / "data" / "skill_memory" / benchmark
            else:
                store_dir = Path(store_dir) / benchmark
        else:
            key = "default"
            if store_dir is None:
                store_dir = Path(__file__).parent.parent.parent / "data" / "skill_memory"

        if key not in cls._instances:
            cls._instances[key] = cls(store_dir, benchmark)
        return cls._instances[key]

    @classmethod
    def reset_instance(cls, benchmark: str = None):
        """重置单例（用于测试或重新初始化）"""
        if benchmark:
            key = benchmark
        else:
            key = "default"

        if key in cls._instances:
            del cls._instances[key]

    def __init__(self, store_dir: str = None, benchmark: str = None):
        if store_dir is None:
            store_dir = Path(__file__).parent.parent.parent / "data" / "skill_memory"
            if benchmark:
                store_dir = store_dir / benchmark
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.benchmark = benchmark

        self.plan_templates: Dict[str, PlanTemplate] = {}
        self.procedural_skills: Dict[str, ProceduralSkill] = {}
        self.failure_guards: Dict[str, FailureGuard] = {}
        self.repair_operators: Dict[str, RepairOperator] = {}
        self.episode_cases: Dict[str, Dict] = {}

        self._load_all()

    def _load_all(self):
        """加载所有存储"""
        self._load_plan_templates()
        self._load_procedural_skills()
        self._load_failure_guards()
        self._load_repair_operators()
        self._load_episode_cases()

    def _load_plan_templates(self):
        path = self.store_dir / "plan_templates.json"
        if path.exists():
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for item in data:
                    template = PlanTemplate(**item)
                    self.plan_templates[template.memory_id] = template

    def _load_episode_cases(self):
        path = self.store_dir / "episode_cases.json"
        if path.exists():
            with open(path, 'r', encoding='utf-8') as f:
                self.episode_cases = json.load(f)
        else:
            self.episode_cases = {}

    def _load_procedural_skills(self):
        path = self.store_dir / "procedural_skills.json"
        if path.exists():
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for item in data:
                    skill = ProceduralSkill(**item)
                    self.procedural_skills[skill.memory_id] = skill

    def _load_failure_guards(self):
        path = self.store_dir / "failure_guards.json"
        if path.exists():
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for item in data:
                    guard = FailureGuard(**item)
                    self.failure_guards[guard.memory_id] = guard

    def _load_repair_operators(self):
        path = self.store_dir / "repair_operators.json"
        if path.exists():
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for item in data:
                    op = RepairOperator(**item)
                    self.repair_operators[op.memory_id] = op

    def _save_procedural_skills(self):
        path = self.store_dir / "procedural_skills.json"
        data = [vars(skill) for skill in self.procedural_skills.values()]
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _save_plan_templates(self):
        path = self.store_dir / "plan_templates.json"
        data = [vars(t) for t in self.plan_templates.values()]
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _save_failure_guards(self):
        path = self.store_dir / "failure_guards.json"
        data = [vars(guard) for guard in self.failure_guards.values()]
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _save_repair_operators(self):
        path = self.store_dir / "repair_operators.json"
        data = [vars(op) for op in self.repair_operators.values()]
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _save_episode_cases(self):
        path = self.store_dir / "episode_cases.json"
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.episode_cases, f, ensure_ascii=False, indent=2)

    def save_episode_case(self, case: Dict) -> bool:
        """保存失败案例"""
        case_id = case.get("case_id", "")
        if not case_id:
            return False
        self.episode_cases[case_id] = case
        self._save_episode_cases()
        return True

    def save_object(self, obj: Any) -> bool:
        """保存对象到对应存储"""
        if isinstance(obj, PlanTemplate):
            self.plan_templates[obj.memory_id] = obj
            self._save_plan_templates()
            return True
        elif isinstance(obj, ProceduralSkill):
            self.procedural_skills[obj.memory_id] = obj
            self._save_procedural_skills()
            return True
        elif isinstance(obj, FailureGuard):
            self.failure_guards[obj.memory_id] = obj
            self._save_failure_guards()
            return True
        elif isinstance(obj, RepairOperator):
            self.repair_operators[obj.memory_id] = obj
            self._save_repair_operators()
            return True
        return False

    def get_procedural_skill(self, memory_id: str) -> Optional[ProceduralSkill]:
        return self.procedural_skills.get(memory_id)

    def get_failure_guard(self, memory_id: str) -> Optional[FailureGuard]:
        return self.failure_guards.get(memory_id)

    def get_repair_operator(self, memory_id: str) -> Optional[RepairOperator]:
        return self.repair_operators.get(memory_id)

    def get_plan_template(self, memory_id: str) -> Optional[PlanTemplate]:
        return self.plan_templates.get(memory_id)

    def get_all_procedural_skills(self) -> List[ProceduralSkill]:
        return list(self.procedural_skills.values())

    def get_all_failure_guards(self) -> List[FailureGuard]:
        return list(self.failure_guards.values())

    def get_all_repair_operators(self) -> List[RepairOperator]:
        return list(self.repair_operators.values())

    def get_all_plan_templates(self) -> List[PlanTemplate]:
        return list(self.plan_templates.values())

    def get_stats(self) -> Dict[str, int]:
        return {
            "plan_templates": len(self.plan_templates),
            "procedural_skills": len(self.procedural_skills),
            "failure_guards": len(self.failure_guards),
            "repair_operators": len(self.repair_operators),
            "episode_cases": len(self.episode_cases),
        }

    def clear(self):
        """清空所有存储"""
        self.plan_templates = {}
        self.procedural_skills = {}
        self.failure_guards = {}
        self.repair_operators = {}
        self.episode_cases = {}

    def load_from_export(self, data: Dict[str, List[Dict]]):
        """从导出数据加载"""
        # 加载 plan_templates
        self.plan_templates = {}
        for item in data.get("plan_templates", []):
            t = PlanTemplate(**item)
            self.plan_templates[t.memory_id] = t

        # 加载 procedural_skills
        self.procedural_skills = {}
        for item in data.get("procedural_skills", []):
            skill = ProceduralSkill(**item)
            self.procedural_skills[skill.memory_id] = skill

        # 加载 failure_guards
        self.failure_guards = {}
        for item in data.get("failure_guards", []):
            guard = FailureGuard(**item)
            self.failure_guards[guard.memory_id] = guard

        # 加载 repair_operators
        self.repair_operators = {}
        for item in data.get("repair_operators", []):
            op = RepairOperator(**item)
            self.repair_operators[op.memory_id] = op

    def export_items(self) -> Dict[str, List[Dict]]:
        return {
            "plan_templates": [vars(t) for t in self.plan_templates.values()],
            "procedural_skills": [vars(s) for s in self.procedural_skills.values()],
            "failure_guards": [vars(g) for g in self.failure_guards.values()],
            "repair_operators": [vars(o) for o in self.repair_operators.values()],
        }
