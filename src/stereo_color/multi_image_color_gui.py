"""Dataset and validation window for the existing color calibration editor."""

import csv
import json
import os
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from matplotlib.figure import Figure

from .calibration_image_io import IMAGE_TYPES, is_raw
from .chart_detection import detect_chart_rois
from .chart_tracking import ChartTemplate
from .color_session_io import camera_identity, input_encoding, linearize_image, load_color_dataset
from .macbeth_generator import MACBETH_PATCHES
from .multi_image_color import _prepare, fit_dataset, sample_image
from .spinnaker_color_export import (
    build_spinnaker_config,
    export_spinnaker_bundle,
    filename_component,
)


class MultiImageWindow(tk.Toplevel):
    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title("Calibração multi-imagem — validação por distância")
        self.geometry("1240x800")
        self.samples = []
        self.comparison_results = {}
        self.results = {}
        self.templates = {}
        self.pending = []
        self._import_queue = []
        self.protocol("WM_DELETE_WINDOW", self.withdraw)
        tk.Label(
            self,
            text="Abra cada imagem na janela principal e marque os patches. Adicione imagens de treino e de validação por câmera.\n"
            "Use ≥8 patches válidos, incluindo ≥2 neutros (19–23). A validação usa neutros para compensar luz; as cores ficam fora do ajuste.",
        ).pack(pady=8)
        form = tk.Frame(self)
        form.pack(fill=tk.X, padx=8)
        tk.Label(form, text="Distância (m, opcional):").pack(side=tk.LEFT)
        self.distance = tk.StringVar(value="")
        tk.Entry(form, textvariable=self.distance, width=8).pack(side=tk.LEFT, padx=4)
        tk.Label(form, text="Grupo:").pack(side=tk.LEFT)
        self.group = tk.StringVar(value="Unknown")
        ttk.Combobox(
            form, textvariable=self.group, values=["Near", "Medium", "Far", "Unknown"], width=10
        ).pack(side=tk.LEFT, padx=4)
        self.role = tk.StringVar(value="Treino")
        ttk.Combobox(
            form, textvariable=self.role, values=["Treino", "Validação"], state="readonly", width=12
        ).pack(side=tk.LEFT, padx=4)
        self.encoding = tk.StringVar(value="sRGB")
        tk.Label(form, text="Codificação original:").pack(side=tk.LEFT)
        ttk.Combobox(
            form,
            textvariable=self.encoding,
            values=["sRGB", "Linear", "Gamma câmera"],
            state="readonly",
            width=9,
        ).pack(side=tk.LEFT, padx=4)
        tk.Button(form, text="Adicionar imagem atual", command=self.add_current).pack(
            side=tk.LEFT, padx=4
        )
        tk.Button(form, text="Remover selecionada", command=self.remove_selected).pack(
            side=tk.LEFT, padx=4
        )
        fitting = tk.Frame(self)
        fitting.pack(fill=tk.X, padx=12, pady=3)
        tk.Label(fitting, text="Domínio de ajuste da CCM:").pack(side=tk.LEFT)
        self.fit_domain = tk.StringVar(value="Linear")
        domain_menu = ttk.Combobox(
            fitting,
            textvariable=self.fit_domain,
            values=["Linear", "sRGB"],
            state="readonly",
            width=10,
        )
        domain_menu.pack(side=tk.LEFT, padx=4)
        domain_menu.bind("<<ComboboxSelected>>", lambda e: self.invalidate())
        tk.Label(
            fitting,
            text="Independente da codificação da entrada; exposição compensada em luz linear.",
        ).pack(side=tk.LEFT, padx=4)
        tk.Label(fitting, text="Âncora dos neutros:").pack(side=tk.LEFT, padx=4)
        self.neutral_anchor = tk.StringVar(value="Cinza mediano")
        anchor_menu = ttk.Combobox(
            fitting,
            textvariable=self.neutral_anchor,
            values=["Branco mais claro", "Cinza mediano"],
            state="readonly",
            width=17,
        )
        anchor_menu.pack(side=tk.LEFT, padx=4)
        anchor_menu.bind("<<ComboboxSelected>>", lambda e: self.invalidate())
        self.preserve_neutrals = tk.BooleanVar(value=True)
        tk.Checkbutton(
            self,
            text="Preservar neutros (ancorar branco pelos patches 19–23)",
            variable=self.preserve_neutrals,
            command=self.invalidate,
        ).pack(anchor="w", padx=12)
        actions = tk.Frame(self)
        actions.pack(fill=tk.X, padx=8, pady=6)
        tk.Button(actions, text="Ajustar CCMs e validar", command=self.fit).pack(
            side=tk.LEFT, padx=4
        )
        tk.Button(actions, text="Comparar Linear / sRGB", command=self.compare_domains).pack(
            side=tk.LEFT, padx=4
        )
        tk.Button(actions, text="Salvar conjunto", command=self.save_dataset).pack(
            side=tk.LEFT, padx=4
        )
        tk.Button(actions, text="Abrir conjunto", command=self.load_dataset).pack(
            side=tk.LEFT, padx=4
        )
        self.export_button = tk.Button(
            actions, text="Exportar Spinnaker + relatório", command=self.export, state=tk.DISABLED
        )
        self.export_button.pack(side=tk.LEFT, padx=4)
        naming = tk.Frame(self)
        naming.pack(fill=tk.X, padx=8, pady=3)
        tk.Label(naming, text="Câmera para exportar:").pack(side=tk.LEFT, padx=4)
        self.export_camera = tk.StringVar(value=app._camera)
        ttk.Combobox(
            naming,
            textvariable=self.export_camera,
            values=["Todas (estéreo)", "Esquerda", "Direita"],
            state="readonly",
            width=17,
        ).pack(side=tk.LEFT, padx=4)
        tk.Label(naming, text="Nome da câmera / prefixo:").pack(side=tk.LEFT, padx=4)
        self.camera_name = tk.StringVar(value="")
        tk.Entry(naming, textvariable=self.camera_name, width=25).pack(side=tk.LEFT, padx=4)
        tk.Label(naming, text="Em branco: left, right ou stereo.").pack(side=tk.LEFT, padx=4)
        automatic = tk.Frame(self)
        automatic.pack(fill=tk.X, padx=8, pady=4)
        tk.Label(automatic, text="Importação automática — câmera:").pack(side=tk.LEFT)
        self.import_camera = tk.StringVar(value=app._camera)
        ttk.Combobox(
            automatic,
            textvariable=self.import_camera,
            values=["Esquerda", "Direita"],
            state="readonly",
            width=10,
        ).pack(side=tk.LEFT, padx=4)
        self.import_button = tk.Button(
            automatic, text="Importar e rotular imagens", command=self.import_images
        )
        self.import_button.pack(side=tk.LEFT, padx=4)
        tk.Button(automatic, text="Revisar selecionada", command=self.review_selected).pack(
            side=tk.LEFT, padx=4
        )
        tk.Button(automatic, text="Corrigir próxima pendente", command=self.review_pending).pack(
            side=tk.LEFT, padx=4
        )
        retry = tk.Frame(self)
        retry.pack(fill=tk.X, padx=8)
        tk.Button(
            retry, text="Usar marcação atual como referência", command=self.seed_current
        ).pack(side=tk.LEFT, padx=4)
        tk.Button(retry, text="Reprocessar pendentes", command=self.retry_pending).pack(
            side=tk.LEFT, padx=4
        )
        tk.Button(
            retry, text="Aplicar grupo às selecionadas", command=self.apply_group_selected
        ).pack(side=tk.LEFT, padx=4)
        split = tk.Frame(self)
        split.pack(fill=tk.X, padx=8, pady=3)
        tk.Label(split, text="Imagens selecionadas:").pack(side=tk.LEFT, padx=4)
        tk.Button(
            split, text="Mover para treino", command=lambda: self.set_selected_role(False)
        ).pack(side=tk.LEFT, padx=4)
        tk.Button(
            split, text="Mover para validação", command=lambda: self.set_selected_role(True)
        ).pack(side=tk.LEFT, padx=4)
        tk.Button(
            split, text="Entrada é sRGB", command=lambda: self.reinterpret_selected("sRGB")
        ).pack(side=tk.LEFT, padx=4)
        tk.Button(
            split, text="Entrada é Linear", command=lambda: self.reinterpret_selected("Linear")
        ).pack(side=tk.LEFT, padx=4)
        tk.Label(
            self,
            text="Marque uma imagem por câmera como referência e importe o lote. Distância opcional; grupo, uso e codificação são comuns ao lote.",
        ).pack()
        columns = (
            "camera",
            "image",
            "distance",
            "group",
            "role",
            "encoding",
            "patches",
            "exposure",
            "before",
            "after",
            "neutral",
            "loo",
        )
        self.table = ttk.Treeview(self, columns=columns, show="headings", selectmode="extended")
        for key, label, width in zip(
            columns,
            [
                "Câmera",
                "Imagem",
                "Distância (m)",
                "Grupo",
                "Uso",
                "Entrada",
                "Válidos",
                "Escala luz",
                "ΔE antes",
                "ΔE após",
                "ΔE neutros",
                "ΔE LOO",
            ],
            [70, 175, 80, 75, 75, 65, 50, 70, 70, 70, 75, 70],
        ):
            self.table.heading(key, text=label)
            self.table.column(key, width=width)
        self.table.pack(fill=tk.BOTH, expand=True, padx=8)
        self.status = tk.StringVar(
            value="Mínimo: duas imagens de treino por câmera. Reserve outras distâncias para validação."
        )
        tk.Label(self, textvariable=self.status, wraplength=1120, justify=tk.LEFT).pack(
            fill=tk.X, padx=8, pady=8
        )
        tk.Label(
            self,
            text="Aplique a CCM no domínio escolhido no ajuste. A compensação de exposição permanece separada, em luz linear.",
            fg="#884400",
        ).pack(pady=4)

    def invalidate(self):
        self.comparison_results = {}
        self.results = {}
        self.export_button.config(state=tk.DISABLED)
        self.refresh()

    def add_current(self):
        app = self.app
        if app._cv_image is None:
            messagebox.showinfo("Imagem", "Abra uma imagem na janela principal.", parent=self)
            return
        try:
            distance = self._distance_value()
            if is_raw(app._image_path):
                self.encoding.set("Linear")
            self.encoding.set(app._input_encoding.get())
            linear = linearize_image(app._cv_image, self.encoding.get(), app._metadata)
            colors, valid = sample_image(linear, app._img_canvas.get_rois(), "Linear")
            sample = dict(
                camera=app._camera,
                name=os.path.basename(app._image_path),
                path=app._image_path,
                distance_m=distance,
                group=self.group.get().strip() or "Unknown",
                validation=self.role.get() == "Validação",
                encoding=self.encoding.get(),
                colors=colors.tolist(),
                valid=valid.tolist(),
                capture_metadata=dict(app._metadata),
                serial=camera_identity(app._metadata, app._camera)[1],
                rois=app._img_canvas.get_rois(),
                patch_labels=[p["name"] for p in MACBETH_PATCHES],
                label_source="reviewed",
            )
            if is_raw(app._image_path):
                sample["raw_config"] = app._raw_settings_for(app._image_path)
            _prepare(sample)
        except (ValueError, OSError) as exc:
            messagebox.showerror("Amostra inválida", str(exc), parent=self)
            return
        self.samples = [
            s
            for s in self.samples
            if (s["camera"], s["path"]) != (sample["camera"], sample["path"])
        ]
        self.samples.append(sample)
        self._cache_template(app._camera, app._cv_image, app._img_canvas.get_rois())
        self.pending = [
            s
            for s in self.pending
            if (s["camera"], s["path"]) != (sample["camera"], sample["path"])
        ]
        self.invalidate()
        self.status.set(
            f"{sample['camera']}: {sample['name']} adicionada; {valid.sum()}/24 patches válidos. Abra a próxima imagem na janela principal."
        )

    def _distance_value(self):
        text = self.distance.get().strip().replace(",", ".")
        if not text:
            return None
        distance = float(text)
        if not np.isfinite(distance) or distance <= 0:
            raise ValueError("Informe distância positiva ou deixe em branco.")
        return distance

    def _cache_template(self, camera, image, rois):
        try:
            template = ChartTemplate(image, rois)
        except (ValueError, cv2.error):
            return False
        self.templates.setdefault(camera, []).insert(0, template)
        self.templates[camera] = self.templates[camera][:3]
        return True

    def seed_current(self):
        app = self.app
        if app._cv_image is None or not self._cache_template(
            app._camera, app._cv_image, app._img_canvas.get_rois()
        ):
            messagebox.showinfo(
                "Referência",
                "Marque ≥8 patches distribuídos no gráfico; a imagem precisa de detalhes visíveis.",
                parent=self,
            )
            return
        self.status.set(
            f"Referência da câmera {app._camera} pronta. Importe imagens ou reprocese as pendentes; geometria e cores serão verificadas."
        )

    def _seed_visible_camera(self):
        app = self.app
        if app._cv_image is not None:
            self._cache_template(app._camera, app._cv_image, app._img_canvas.get_rois())

    def _locate(self, image, camera):
        for template in self.templates.get(camera, []):
            try:
                return template.locate(image), "reference-registration"
            except (ValueError, cv2.error):
                pass
        return detect_chart_rois(image), "automatic"

    def retry_pending(self):
        if self._import_queue:
            return
        if not self.pending:
            messagebox.showinfo("Pendentes", "Nenhuma imagem pendente.", parent=self)
            return
        self._seed_visible_camera()
        self._import_queue = [
            {k: v for k, v in sample.items() if k != "error"} for sample in self.pending
        ]
        self._import_total = len(self._import_queue)
        self._import_ok = 0
        self.import_button.config(state=tk.DISABLED)
        self.after(1, self._import_next)

    def import_images(self):
        if self._import_queue:
            return
        try:
            distance = self._distance_value()
        except ValueError as exc:
            messagebox.showerror("Distância", str(exc), parent=self)
            return
        paths = filedialog.askopenfilenames(
            parent=self, title="Imagens da mesma câmera e distância", filetypes=IMAGE_TYPES
        )
        if not paths:
            return
        self._seed_visible_camera()
        self._import_queue = [
            dict(
                path=path,
                camera=self.import_camera.get(),
                distance_m=distance,
                group=self.group.get().strip() or "Unknown",
                validation=self.role.get() == "Validação",
                encoding=self.encoding.get(),
            )
            for path in paths
        ]
        self._import_total = len(paths)
        self._import_ok = 0
        self.import_button.config(state=tk.DISABLED)
        self.after(1, self._import_next)

    def _import_next(self):
        if not self._import_queue:
            self.import_button.config(state=tk.NORMAL)
            self.status.set(
                f"Importação: {self._import_ok}/{self._import_total} imagens rotuladas; {len(self.pending)} pendentes. Revise as caixas antes de ajustar as CCMs."
            )
            return
        entry = self._import_queue.pop(0)
        self.status.set(
            f"Detectando {os.path.basename(entry['path'])}… {self._import_total-len(self._import_queue)}/{self._import_total}"
        )
        try:
            image = self.app._read_image(entry["path"], entry.get("raw_config"))
            metadata = self.app._capture_metadata.get(str(entry["path"]), {})
            entry["camera"], entry["serial"], entry["model"] = camera_identity(
                metadata, entry["camera"]
            )
            entry["capture_metadata"] = metadata
            entry["encoding"] = input_encoding(entry["path"], metadata, entry["encoding"])
            if is_raw(entry["path"]):
                entry["encoding"] = "Linear"
                entry["raw_config"] = self.app._raw_settings_for(entry["path"])
            rois, source = self._locate(image, entry["camera"])
            linear = linearize_image(image, entry["encoding"], metadata)
            colors, valid = sample_image(linear, rois, "Linear")
            sample = dict(
                entry,
                name=os.path.basename(entry["path"]),
                rois=rois,
                colors=colors.tolist(),
                valid=valid.tolist(),
                patch_labels=[p["name"] for p in MACBETH_PATCHES],
                label_source=source,
            )
            _prepare(sample)
            key = (entry["camera"], entry["path"])
            self.samples = [s for s in self.samples if (s["camera"], s["path"]) != key]
            self.samples.append(sample)
            self.pending = [s for s in self.pending if (s["camera"], s["path"]) != key]
            self._import_ok += 1
            self.invalidate()
        except (ValueError, OSError, cv2.error) as exc:
            entry["error"] = str(exc)
            self.pending = [
                s
                for s in self.pending
                if (s["camera"], s["path"]) != (entry["camera"], entry["path"])
            ]
            self.pending.append(entry)
        self.after(1, self._import_next)

    def _review(self, sample):
        try:
            image = self.app._read_image(sample["path"], sample.get("raw_config"))
        except (ValueError, OSError, cv2.error) as exc:
            messagebox.showerror("Imagem", str(exc), parent=self)
            return
        self.app._remember_camera()
        self.app._capture_metadata[str(sample["path"])] = dict(
            sample.get("capture_metadata", self.app._capture_metadata.get(str(sample["path"]), {}))
        )
        self.app._load_camera(sample["camera"], sample["path"], image)
        self.app._input_encoding.set(sample["encoding"])
        if sample.get("rois"):
            try:
                self.app._restore_rois(sample["rois"])
            except ValueError as exc:
                messagebox.showerror("ROIs", str(exc), parent=self)
                return
        self.distance.set("" if sample.get("distance_m") is None else str(sample["distance_m"]))
        self.group.set(sample.get("group", "Unknown"))
        self.role.set("Validação" if sample["validation"] else "Treino")
        self.encoding.set(sample["encoding"])
        self.app._update_status()
        self.app.lift()
        self.status.set(
            "Revise/corrija as caixas na janela principal; depois clique em Adicionar imagem atual para atualizar a amostra."
        )

    def review_selected(self):
        selected = self.table.selection()
        if selected:
            self._review(self.samples[int(selected[0])])

    def review_pending(self):
        if not self.pending:
            messagebox.showinfo("Pendentes", "Nenhuma imagem pendente.", parent=self)
            return
        sample = self.pending[0]
        self._review(sample)
        self.status.set(
            f"Pendente: {sample['error']} Corrija na janela principal e adicione novamente. Restantes: {len(self.pending)}."
        )

    def apply_group_selected(self):
        selected = self.table.selection()
        if not selected:
            messagebox.showinfo(
                "Grupo",
                "Selecione uma ou mais imagens na tabela e escolha o grupo no campo acima.",
                parent=self,
            )
            return
        group = self.group.get().strip() or "Unknown"
        for item in selected:
            sample = self.samples[int(item)]
            sample["group"] = group
            # Group is report metadata; keep existing fitted matrices and errors.
            for row in self.results.get(sample["camera"], {}).get("images", []):
                if row["path"] == sample["path"]:
                    row["group"] = group
        self.refresh()
        self.status.set(
            f"Grupo «{group}» aplicado a {len(selected)} imagem(ns). Salve o conjunto ou exporte o relatório atualizado."
        )

    def set_selected_role(self, validation):
        selected = self.table.selection()
        if not selected:
            messagebox.showinfo(
                "Treino / validação",
                "Selecione uma ou mais imagens na tabela (Ctrl ou Shift).",
                parent=self,
            )
            return
        changed = 0
        for item in selected:
            sample = self.samples[int(item)]
            if sample["validation"] != bool(validation):
                sample["validation"] = bool(validation)
                changed += 1
        if changed:
            # A changed split invalidates both the fitted CCM and held-out metrics.
            self.invalidate()
        role = "validação" if validation else "treino"
        self.status.set(
            f"{len(selected)} imagem(ns) definida(s) como {role}. "
            + (
                "Recalcule as CCMs e a validação antes de exportar."
                if changed
                else "A divisão já estava aplicada."
            )
        )

    def remove_selected(self):
        selected = self.table.selection()
        if selected:
            for index in sorted(map(int, selected), reverse=True):
                self.samples.pop(index)
            self.invalidate()

    def refresh(self):
        selected = self.table.selection()
        self.table.delete(*self.table.get_children())
        for index, s in enumerate(self.samples):
            report = next(
                (
                    r
                    for r in self.results.get(s["camera"], {}).get("images", [])
                    if r["path"] == s["path"]
                ),
                {},
            )
            self.table.insert(
                "",
                tk.END,
                iid=str(index),
                values=(
                    s["camera"],
                    s["name"],
                    s.get("distance_m") if s.get("distance_m") is not None else "—",
                    s.get("group", "Unknown"),
                    "Validação" if s["validation"] else "Treino",
                    s["encoding"],
                    sum(s["valid"]),
                    f"{report['exposure_scale']:.3f}" if report else "—",
                    f"{report['delta_e_before']:.2f}" if report else "—",
                    f"{report['delta_e_after']:.2f}" if report else "—",
                    (
                        f"{report['neutral_delta_e_after']:.2f}"
                        if "neutral_delta_e_after" in report
                        else "—"
                    ),
                    f"{report['loo_delta_e']:.2f}" if "loo_delta_e" in report else "—",
                ),
            )
        self.table.selection_set([item for item in selected if self.table.exists(item)])

    def reinterpret_selected(self, encoding):
        selected = self.table.selection()
        if not selected:
            messagebox.showinfo(
                "Codificação",
                "Selecione as imagens cuja codificação original deseja corrigir.",
                parent=self,
            )
            return
        updates = []
        try:
            for item in selected:
                sample = self.samples[int(item)]
                rois = sample.get("rois")
                if not rois or len(rois) != 24:
                    raise ValueError(
                        f"{sample['name']}: conjunto antigo sem ROIs. Revise e adicione esta imagem novamente uma vez para salvar as marcações."
                    )
                if is_raw(sample["path"]) and encoding != "Linear":
                    raise ValueError(
                        "Bayer bruto é medido em Linear. Para comparar sRGB, altere o domínio de ajuste da CCM, não a codificação da captura."
                    )
                image = self.app._read_image(sample["path"], sample.get("raw_config"))
                colors, valid = sample_image(image, rois, encoding)
                updated = dict(
                    sample, encoding=encoding, colors=colors.tolist(), valid=valid.tolist()
                )
                _prepare(updated)
                updates.append((int(item), updated))
        except (ValueError, OSError, cv2.error) as exc:
            messagebox.showerror("Reprocessar entrada", str(exc), parent=self)
            return
        for index, sample in updates:
            self.samples[index] = sample
        self.invalidate()
        self.status.set(
            f"{len(updates)} imagem(ns) relida(s) como {encoding}. ROIs preservadas. Escolha o domínio de ajuste ou compare Linear / sRGB."
        )

    def _fit_groups(self, domain):
        if not self.samples:
            raise ValueError("Adicione imagens primeiro.")
        results = {}
        for camera in sorted({s["camera"] for s in self.samples}):
            group = [s for s in self.samples if s["camera"] == camera]
            # Every sample stores linear measurements, decoded according to its
            # own input encoding. Mixed input encodings can safely share a fit.
            results[camera] = fit_dataset(
                group,
                preserve_neutrals=self.preserve_neutrals.get(),
                fit_domain=domain,
                neutral_anchor=(
                    "brightest" if self.neutral_anchor.get() == "Branco mais claro" else "median"
                ),
            )
            encodings = sorted({s["encoding"] for s in group})
            results[camera]["input_encoding"] = encodings[0] if len(encodings) == 1 else "Mixed"
            results[camera]["input_encodings"] = encodings
        return results

    def compare_domains(self):
        try:
            comparison = {domain: self._fit_groups(domain) for domain in ("Linear", "sRGB")}
        except ValueError as exc:
            messagebox.showerror("Comparar", str(exc), parent=self)
            return
        self.comparison_results = comparison
        self.results = comparison[self.fit_domain.get()]
        self.export_button.config(state=tk.NORMAL)
        self.refresh()
        window = tk.Toplevel(self)
        window.title("Comparação CCM — mesmos dados, treino e validação")
        columns = ("camera", "domain", "training", "validation", "loo", "neutral", "white")
        table = ttk.Treeview(window, columns=columns, show="headings", height=6)
        for key, title in zip(
            columns,
            [
                "Câmera",
                "Domínio",
                "ΔE treino",
                "ΔE validação",
                "ΔE LOO",
                "ΔE neutros (todas)",
                "ΔE branco (todas)",
            ],
        ):
            table.heading(key, text=title)
            table.column(key, width=140)
        table.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        def mean(rows, key):
            values = [r[key] for r in rows if r.get(key) is not None]
            return f"{np.mean(values):.2f}" if values else "—"

        for domain, results in comparison.items():
            for camera, result in results.items():
                rows = result["images"]
                table.insert(
                    "",
                    tk.END,
                    values=(
                        camera,
                        domain,
                        mean([r for r in rows if r["role"] == "training"], "delta_e_after"),
                        mean([r for r in rows if r["role"] == "validation"], "delta_e_after"),
                        mean(rows, "loo_delta_e"),
                        mean(rows, "neutral_delta_e_after"),
                        mean(rows, "white_delta_e_after"),
                    ),
                )
        tk.Label(
            window,
            text="Compare principalmente ΔE de validação/LOO. A exportação usa o domínio escolhido na janela principal.",
        ).pack(padx=8, pady=8)
        self.status.set(
            "Comparação concluída com a mesma divisão de treino/validação. Exportação usa "
            + self.fit_domain.get()
            + "."
        )

    def fit(self):
        try:
            self.results = self._fit_groups(self.fit_domain.get())
            self.comparison_results = {}
        except ValueError as exc:
            messagebox.showerror("Calibração", str(exc), parent=self)
            return
        self.export_button.config(state=tk.NORMAL)
        self.refresh()
        summaries = []
        for camera, result in self.results.items():
            held = [r for r in result["images"] if r["role"] == "validation"]
            if held:
                summaries.append(
                    f"{camera}: ΔE validação médio {np.mean([r['delta_e_after'] for r in held]):.2f}; pior imagem {max(r['delta_e_after'] for r in held):.2f}"
                )
            else:
                summaries.append(f"{camera}: sem imagens reservadas para validação")
        self.status.set(
            " | ".join(summaries)
            + ". LOO = imagem inteira excluída do ajuste (≥3 treinos). Erros crescentes com distância indicam limite da CCM compartilhada."
        )

    def save_dataset(self):
        path = filedialog.asksaveasfilename(
            parent=self, defaultextension=".json", initialfile="color_dataset.json"
        )
        if path:
            # JSON null represents unmarked patches; avoid nonstandard NaN tokens.
            data = json.loads(json.dumps(self.samples), parse_constant=lambda _: None)
            try:
                Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
            except OSError as exc:
                messagebox.showerror("Salvar", str(exc), parent=self)

    def load_dataset(self, path=None):
        if not path:
            path = filedialog.askopenfilename(parent=self, filetypes=[("Conjunto JSON", "*.json")])
        if not path:
            return
        try:
            samples = load_color_dataset(path)
            self.samples = samples
            self.invalidate()
            self.import_camera.set(samples[0]["camera"])
            self.export_camera.set(samples[0]["camera"])
            self.status.set(
                f"{len(samples)} imagens carregadas; câmera e serial vêm do JSON de captura."
            )
            first = next((sample for sample in samples if Path(sample["path"]).is_file()), None)
            if first is not None:
                self._review(first)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            messagebox.showerror("Abrir conjunto", str(exc), parent=self)

    def _export_prefix(self, results):
        name = self.camera_name.get().strip()
        if not name:
            name = "stereo" if len(results) > 1 else ("left" if "Esquerda" in results else "right")
        return filename_component(name)

    def export(self):
        if not self.results:
            return
        selected = self.export_camera.get()
        results = (
            self.results
            if selected == "Todas (estéreo)"
            else {camera: result for camera, result in self.results.items() if camera == selected}
        )
        if not results:
            messagebox.showinfo(
                "Exportar",
                f"Não há resultado para a câmera {selected}. Confira a câmera atribuída às imagens e recalcule.",
                parent=self,
            )
            return
        try:
            prefix = self._export_prefix(results)
        except ValueError as exc:
            messagebox.showerror("Nome da câmera", str(exc), parent=self)
            return
        try:
            configs = {}
            for camera, result in results.items():
                training = [
                    s
                    for s in self.samples
                    if s["camera"] == camera and not s.get("validation", False)
                ]
                serials = {
                    s.get("serial") or camera_identity(s.get("capture_metadata", {}), camera)[1]
                    for s in training
                }
                serials.discard("")
                if len(serials) > 1:
                    raise ValueError(
                        f"{camera}: o conjunto mistura números de série; separe as câmeras."
                    )
                metadata = next(
                    (
                        s.get("capture_metadata", {})
                        for s in training
                        if camera_identity(s.get("capture_metadata", {}), camera)[1]
                    ),
                    training[0].get("capture_metadata", {}) if training else {},
                )
                for sample in training:
                    # Validate each capture's ISP state, not only the representative.
                    build_spinnaker_config(
                        result["matrix"],
                        camera,
                        sample.get("capture_metadata", {}),
                        fit_domain=result.get("fit_domain", "Linear"),
                    )
                configs[camera] = build_spinnaker_config(
                    result["matrix"],
                    camera,
                    metadata,
                    source_images=[sample["path"] for sample in training],
                    fit_domain=result.get("fit_domain", "Linear"),
                )
        except ValueError as exc:
            messagebox.showerror("Exportar Spinnaker", str(exc), parent=self)
            return
        folder = filedialog.askdirectory(parent=self, title="Exportar calibração multi-imagem")
        if not folder or not self.results:
            return
        try:
            folder = Path(folder)
            for camera, config in configs.items():
                identity = config["camera"]
                base = "color" if prefix == identity["side"] else prefix
                name = (
                    base
                    + "_"
                    + identity["side"]
                    + ("_" + identity["serial"] if identity["serial"] else "")
                )
                export_spinnaker_bundle(folder, name, config)
            with (folder / f"{prefix}_multi_image_color_ccm.yaml").open("w", encoding="utf-8") as f:
                domain = next(iter(results.values())).get("fit_domain", "Linear")
                f.write(
                    f"# CCM {domain}; compensação de exposição em luz linear. Veja {prefix}_color_validation.json.\n"
                )
                f.write(f"ccm_domain: {domain}\nexposure_domain: Linear\n")
                for camera, result in results.items():
                    side = "left" if camera == "Esquerda" else "right"
                    f.write(
                        f"color_ccm_{side}: {json.dumps(np.array(result['matrix']).reshape(9).tolist(),allow_nan=False)}\n"
                    )
            (folder / f"{prefix}_color_validation.json").write_text(
                json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
            )
            fields = [
                "camera",
                "name",
                "path",
                "distance_m",
                "group",
                "role",
                "valid_patches",
                "exposure_scale",
                "rmse_before",
                "rmse_after",
                "delta_e_before",
                "delta_e_after",
                "neutral_delta_e_after",
                "white_delta_e_after",
                "loo_delta_e",
            ]
            with (folder / f"{prefix}_color_validation.csv").open(
                "w", newline="", encoding="utf-8"
            ) as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                for camera, result in results.items():
                    for row in result["images"]:
                        writer.writerow(dict(camera=camera, **row))
            fig = Figure(figsize=(10, 5), layout="constrained")
            ax = fig.subplots()
            all_rows = [r for result in results.values() for r in result["images"]]
            numeric = all(r.get("distance_m") is not None for r in all_rows)

            def label(row):
                if row.get("group", "Unknown") != "Unknown":
                    return row["group"]
                return f"{row['distance_m']} m" if row.get("distance_m") is not None else "Unknown"

            groups = list(dict.fromkeys(label(r) for r in all_rows))

            def position(row):
                return row["distance_m"] if numeric else groups.index(label(row))

            for camera, result in results.items():
                for role, marker in [("training", "o"), ("validation", "x")]:
                    rows = [r for r in result["images"] if r["role"] == role]
                    if rows:
                        ax.scatter(
                            [position(r) for r in rows],
                            [r["delta_e_after"] for r in rows],
                            marker=marker,
                            label=f"{camera}: {role}",
                        )
                loo = [r for r in result["images"] if "loo_delta_e" in r]
                if loo:
                    ax.scatter(
                        [position(r) for r in loo],
                        [r["loo_delta_e"] for r in loo],
                        marker="+",
                        label=f"{camera}: LOO",
                    )
            if not numeric:
                ax.set_xticks(range(len(groups)), groups)
            ax.set(
                xlabel="Distância (m)" if numeric else "Grupo (distância desconhecida)",
                ylabel="ΔE76 médio",
                title="CCM compartilhada — validação (luz normalizada)",
            )
            ax.legend()
            ax.grid(alpha=0.25)
            fig.savefig(folder / f"{prefix}_color_validation_distance.png", dpi=160)
            self.status.set(f"Arquivos da câmera «{prefix}» salvos em {folder}")
        except (OSError, ValueError) as exc:
            messagebox.showerror("Exportar", str(exc), parent=self)


def launch_gui():
    """Open the image editor and dataset window when run directly or as a module."""
    from .color_calibration_gui import ColorCalibrationApp

    app = ColorCalibrationApp()
    app.after(0, app._open_multi_image)
    app.mainloop()


if __name__ == "__main__":
    launch_gui()
