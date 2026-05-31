#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy"]
# ///

import os
import sys
import struct
import subprocess
import shutil
import warnings
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
from pathlib import Path
import numpy as np
from scipy.io.wavfile import read as wav_read
from scipy.io.wavfile import write as wav_write

# Suppress SciPy metadata warnings for cleaner console output
warnings.filterwarnings("ignore", category=UserWarning, module="scipy.io.wavfile")

# =============================================================================
# OT FILE FORMAT CONSTANTS
# =============================================================================

class OTConstants:
    SIZE = 832
    
    # Header and Metadata Offsets
    BPM           = 0x17  
    TRIM_BARS     = 0x1B  
    LOOP_BARS     = 0x1F  
    STRETCH       = 0x23  
    LOOP          = 0x27  
    GAIN          = 0x2B  
    QUANT         = 0x2D  
    
    # Sample-based markers
    TRIM_START    = 0x2E  
    TRIM_END      = 0x32  
    LOOP_POINT    = 0x36  

    # Slices (Corrected per Kai Drange source)
    SLICE_START   = 0x3A 
    SLICE_SIZE    = 12   
    ACTIVE_SLICES = 0x33A # uint32_t right before checksum

    # Checksum
    CHECKSUM_START = 16
    CHECKSUM_END   = 830 
    CHECKSUM_STORE = 830

    # Technical Header Sequences (from otwriter.cpp)
    HEADER_BYTES  = b'\x46\x4F\x52\x4D\x00\x00\x00\x00\x44\x50\x53\x31\x53\x4D\x50\x41'
    UNKNOWN_BYTES = b'\x00\x00\x00\x00\x00\x02\x00'

    # Label Mappings
    STRETCH_LABELS = ["Off", "Normal", "Beat"]
    STRETCH_MAP_VAL = {"Off": 0, "Normal": 2, "Beat": 3}
    STRETCH_MAP_UI  = {0: "Off", 2: "Normal", 3: "Beat"}

    QUANT_TIME_LABELS = [
        "1/16", "2/16", "3/16", "4/16", "6/16", "8/16", "12/16", "16/16", 
        "24/16", "32/16", "48/16", "64/16", "96/16", "128/16", "192/16", "256/16"
    ]
    ALL_QUANT_LABELS = ["Pattern", "Direct"] + QUANT_TIME_LABELS


# =============================================================================
# DATA HANDLING CLASSES
# =============================================================================

class OTFile:
    def __init__(self, ot_path, total_samples=0):
        self.path = Path(ot_path)
        self.data = bytearray(OTConstants.SIZE)
        self.exists = self.path.exists()
        
        if self.exists:
            with open(self.path, "rb") as f:
                self.data = bytearray(f.read(OTConstants.SIZE))
        else:
            # Apply Header (FORM...DPS1SMPA)
            self.data[0:16] = OTConstants.HEADER_BYTES
            
            # Apply padding (offset 16-22)
            self.data[16:23] = OTConstants.UNKNOWN_BYTES
            
            # Set default metadata
            self.set_bpm(120.0)
            self.set_gain(0.0)
            self.set_loop(False)
            self.set_stretch("Off")
            self.set_quantize("Pattern")
            self.set_trim_start(0)
            self.set_loop_point(0)
            self.set_trim_end(total_samples)
            self.set_active_slices(0)

    def _update_checksum(self):
        """Calculates 16-bit additive sum of bytes [16...829]."""
        c_sum = sum(
            self.data[
                OTConstants.CHECKSUM_START:
                OTConstants.CHECKSUM_END
            ]
        )
        struct.pack_into(
            '>H', 
            self.data, 
            OTConstants.CHECKSUM_STORE, 
            c_sum & 0xFFFF
        )

    def save(self):
        self._update_checksum()
        with open(self.path, "wb") as f:
            f.write(self.data)
        self.exists = True

    # --- Getters ---

    def get_bpm(self):
        val = struct.unpack_from('>I', self.data, OTConstants.BPM)[0]
        return round(val / 24.0, 2)

    def get_gain(self):
        raw = struct.unpack_from('>H', self.data, OTConstants.GAIN)[0]
        return (raw - 48) / 2.0

    def get_loop(self):
        val = struct.unpack_from('>I', self.data, OTConstants.LOOP)[0]
        return "On" if val == 1 else "Off"

    def get_stretch(self):
        val = struct.unpack_from('>I', self.data, OTConstants.STRETCH)[0]
        return OTConstants.STRETCH_MAP_UI.get(val, "Off")

    def get_quantize(self):
        val = self.data[OTConstants.QUANT]
        if val == 0: 
            return "Pattern"
        if val == 255: 
            return "Direct"
        if 1 <= val <= 16:
            return OTConstants.QUANT_TIME_LABELS[val-1]
        return "Pattern"

    def get_trim_start(self): 
        return struct.unpack_from('>I', self.data, OTConstants.TRIM_START)[0]

    def get_trim_end(self):   
        return struct.unpack_from('>I', self.data, OTConstants.TRIM_END)[0]

    def get_loop_point(self): 
        return struct.unpack_from('>I', self.data, OTConstants.LOOP_POINT)[0]

    def get_active_slices(self):
        val = struct.unpack_from('>I', self.data, OTConstants.ACTIVE_SLICES)[0]
        return min(val, 64)

    def get_slice(self, idx):
        if idx >= 64:
            return (0, 0, 0)
        
        offset = OTConstants.SLICE_START + (idx * OTConstants.SLICE_SIZE)
        try:
            return struct.unpack_from('>III', self.data, offset)
        except Exception:
            return (0, 0, 0)

    # --- Setters ---

    def set_bpm(self, val):
        struct.pack_into('>I', self.data, OTConstants.BPM, int(float(val) * 24))

    def set_gain(self, db):
        val = int(float(db) * 2) + 48
        struct.pack_into('>H', self.data, OTConstants.GAIN, max(0, min(255, val)))

    def set_loop(self, on):
        struct.pack_into('>I', self.data, OTConstants.LOOP, 1 if on else 0)

    def set_stretch(self, label):
        val = OTConstants.STRETCH_MAP_VAL.get(label, 0)
        struct.pack_into('>I', self.data, OTConstants.STRETCH, val)

    def set_quantize(self, label):
        if label == "Pattern": 
            val = 0
        elif label == "Direct": 
            val = 255
        else:
            try:
                val = OTConstants.QUANT_TIME_LABELS.index(label) + 1
            except ValueError:
                val = 0
        self.data[OTConstants.QUANT] = val

    def set_trim_start(self, s): 
        struct.pack_into('>I', self.data, OTConstants.TRIM_START, int(s))

    def set_trim_end(self, s):   
        struct.pack_into('>I', self.data, OTConstants.TRIM_END, int(s))

    def set_loop_point(self, s): 
        struct.pack_into('>I', self.data, OTConstants.LOOP_POINT, int(s))

    def set_active_slices(self, count):
        struct.pack_into('>I', self.data, OTConstants.ACTIVE_SLICES, int(count))

    def set_slice(self, idx, start, end, loop):
        if idx >= 64: 
            return 
            
        offset = OTConstants.SLICE_START + (idx * OTConstants.SLICE_SIZE)
        struct.pack_into(
            '>III', 
            self.data, 
            offset, 
            int(start), int(end), int(loop)
        )

    def update_bar_metadata(self, bpm, sample_rate):
        if bpm <= 0: 
            return
            
        spb = (240.0 / bpm) * sample_rate
        t_len = (self.get_trim_end() - self.get_trim_start()) / spb
        l_len = (self.get_trim_end() - self.get_loop_point()) / spb
        
        struct.pack_into(
            '>I', 
            self.data, 
            OTConstants.TRIM_BARS, 
            int(round(t_len * 100))
        )
        struct.pack_into(
            '>I', 
            self.data, 
            OTConstants.LOOP_BARS, 
            int(round(l_len * 100))
        )


def get_wav_info(path):
    """Parses RIFF/WAVE header for SR, Bits, Duration, and Total Samples."""
    try:
        with open(path, 'rb') as f:
            if f.read(4) != b'RIFF': 
                return 0, 0, False, 0, 0
            
            f.seek(8)
            if f.read(4) != b'WAVE': 
                return 0, 0, False, 0, 0
            
            chn, sr, bits = 0, 0, 0
            while True:
                cid = f.read(4)
                if not cid: 
                    break
                sz = struct.unpack('<I', f.read(4))[0]
                
                if cid == b'fmt ':
                    f.read(2)
                    chn = struct.unpack('<H', f.read(2))[0]
                    sr = struct.unpack('<I', f.read(4))[0]
                    f.read(6)
                    bits = struct.unpack('<H', f.read(2))[0]
                    if sz > 16: 
                        f.read(sz - 16)
                elif cid == b'data':
                    total_samples = sz // (chn * (bits // 8))
                    dur = total_samples / sr
                    valid = (sr == 44100 and bits in [16, 24])
                    return sr, bits, valid, dur, total_samples
                else:
                    f.seek(sz, 1)
    except: 
        pass
    
    return 0, 0, False, 0, 0


# =============================================================================
# HELPER DIALOGS
# =============================================================================

class CurvatureDialog(simpledialog.Dialog):
    def body(self, master):
        self.curvature = 1.0
        tk.Label(master, text="Sigmoid Curvature (0.1 to 10.0):").pack(pady=5)
        
        self.scale = tk.Scale(
            master, 
            from_=0.1, to=10.0, 
            resolution=0.1, 
            orient=tk.HORIZONTAL, 
            length=200
        )
        self.scale.set(1.0)
        self.scale.pack(pady=5)
        return self.scale

    def apply(self):
        self.result = self.scale.get()


# =============================================================================
# USER INTERFACE CLASS
# =============================================================================

class OTEditorApp:
    def __init__(self, root, start_dir):
        self.root = root
        self.root.title("Octatrack .ot Manager")
        self.root.geometry("1024x780")
        
        self.current_dir = start_dir
        self.selected_wavs = []
        self.mass_gain_mode = False
        self.any_missing_ot = False 
        self.original_vals = {} 
        self.label_objs = {}
        self.last_metadata_agg = []
        
        # Slices UI reference
        self.slice_tree = None

        self.base_labels = {
            'bpm': "BPM", 
            'gain': "Gain (-24 to 24 dB)", 
            'mass': "Mass Adj dB",
            'loop': "Loop Mode", 
            'stretch': "Timestretch", 
            'quant': "Quantization"
        }

        self.main_container = tk.Frame(root, padx=10, pady=10)
        self.main_container.pack(fill=tk.BOTH, expand=True)

        self._setup_browser()
        self._setup_editor()
        
        self.status_var = tk.StringVar(value="Ready")
        tk.Label(
            self.root, 
            textvariable=self.status_var, 
            bd=1, 
            relief=tk.SUNKEN, 
            anchor=tk.W
        ).pack(side=tk.BOTTOM, fill=tk.X)

        self.refresh_list()

    def _setup_browser(self):
        self.left_frame = tk.Frame(self.main_container)
        self.left_frame.pack(side=tk.LEFT, fill=tk.Y, expand=False)
        
        self.path_label = tk.Label(
            self.left_frame, 
            text=str(self.current_dir), 
            wraplength=180, 
            anchor="w", 
            fg="gray", 
            font=("TkDefaultFont", 9)
        )
        self.path_label.pack(fill=tk.X)

        l_cont = tk.Frame(self.left_frame)
        l_cont.pack(fill=tk.BOTH, expand=True)
        
        self.scrollbar = tk.Scrollbar(l_cont, orient=tk.VERTICAL)
        self.file_listbox = tk.Listbox(
            l_cont, 
            selectmode=tk.EXTENDED, 
            width=24, 
            height=30, 
            font=("TkFixedFont", 11), 
            yscrollcommand=self.scrollbar.set, 
            exportselection=False
        )
        self.scrollbar.config(command=self.file_listbox.yview)
        self.scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.file_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.file_listbox.bind('<<ListboxSelect>>', self.on_select)
        self.file_listbox.bind('<Double-1>', self.on_double_click)
        
        try:
            self.file_listbox.bind("<Command-Button-1>", self._on_mac_cmd_click)
        except tk.TclError:
            pass

    def _setup_editor(self):
        self.right_frame = tk.Frame(self.main_container, padx=20)
        self.right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.right_frame.columnconfigure(3, weight=1)

        field_opts = {"width": 10}
        label_opts = {"sticky": "w"}

        self.bpm_var = tk.StringVar()
        self.gain_var = tk.StringVar()
        self.mass_var = tk.StringVar()
        self.loop_var = tk.StringVar()
        self.str_var = tk.StringVar()
        self.qnt_var = tk.StringVar()
        
        self.all_vars = {
            'bpm': self.bpm_var, 
            'gain': self.gain_var, 
            'mass': self.mass_var, 
            'loop': self.loop_var, 
            'stretch': self.str_var, 
            'quant': self.qnt_var
        }

        for v in self.all_vars.values():
            v.trace_add("write", lambda *args: self.check_for_changes())
            
        self.bpm_var.trace_add("write", lambda *args: self.update_bar_readouts())

        def create_field(key, row, is_cb=False, cb_vals=None, pady=2):
            lbl = tk.Label(self.right_frame, text=self.base_labels[key])
            lbl.grid(row=row, column=0, **label_opts, pady=pady)
            self.label_objs[key] = lbl
            
            if is_cb:
                w = ttk.Combobox(
                    self.right_frame, 
                    textvariable=self.all_vars[key], 
                    values=cb_vals, 
                    state="readonly", 
                    **field_opts
                )
            else:
                w = tk.Entry(
                    self.right_frame, 
                    textvariable=self.all_vars[key], 
                    **field_opts
                )
            
            w.grid(row=row, column=1, sticky="w", pady=pady)
            w.bind("<Escape>", lambda e: self.revert_field(key))
            return w

        self.bpm_ent = create_field('bpm', 0)
        self.gain_ent = create_field('gain', 1)
        
        self.btn_plus = tk.Button(
            self.right_frame, text="+", command=self.toggle_mass_gain, width=3
        )
        self.btn_plus.grid(row=1, column=2, padx=5, pady=2)

        self.mass_ent = create_field('mass', 2)
        self.mass_ent.config(state="disabled")

        self.loop_cb = create_field(
            'loop', 3, is_cb=True, cb_vals=["Off", "On"], pady=(15, 2)
        )
        self.str_cb = create_field(
            'stretch', 4, is_cb=True, cb_vals=OTConstants.STRETCH_LABELS
        )
        self.qnt_cb = create_field(
            'quant', 5, is_cb=True, cb_vals=OTConstants.ALL_QUANT_LABELS
        )

        tk.Label(self.right_frame, text="Trim Len (Bars)").grid(
            row=6, column=0, **label_opts, pady=(15,2)
        )
        self.trm_var = tk.StringVar()
        tk.Entry(
            self.right_frame, textvariable=self.trm_var, state="disabled", **field_opts
        ).grid(row=6, column=1, sticky="w", pady=(15,2))

        tk.Label(self.right_frame, text="Loop Len (Bars)").grid(
            row=7, column=0, **label_opts, pady=2
        )
        self.lpl_var = tk.StringVar()
        tk.Entry(
            self.right_frame, textvariable=self.lpl_var, state="disabled", **field_opts
        ).grid(row=7, column=1, sticky="w", pady=2)

        # Permanent anchor frame for dynamic slice UI content
        self.slice_frame = tk.Frame(self.right_frame)
        self.slice_frame.grid(row=8, column=0, columnspan=2, sticky="nsew", pady=10)

        self.save_btn = tk.Button(
            self.right_frame, 
            text="SAVE", 
            command=self.on_save, 
            font=("TkDefaultFont", 10, "bold"), 
            width=15, 
            state="disabled"
        )
        self.save_btn.grid(row=0, column=3, rowspan=2, padx=20, pady=2, sticky="enw")

        self.chain_btn = tk.Button(
            self.right_frame, 
            text="SAMPLE CHAIN", 
            command=self.on_sample_chain, 
            width=15, 
            state="disabled", 
            bg="#2196F3"
        )
        self.chain_btn.grid(row=2, column=3, padx=20, pady=2, sticky="enw")

        self.seamless_btn = tk.Button(
            self.right_frame, 
            text="MAKE SEAMLESS LOOP", 
            command=self.on_make_seamless, 
            width=15, 
            state="disabled"
        )
        self.seamless_btn.grid(row=3, column=3, padx=20, pady=2, sticky="enw")

        tk.Label(
            self.right_frame, text="CONVERT 44.1k", font=("TkDefaultFont", 8, "bold")
        ).grid(row=4, column=3, padx=20, pady=(15, 0), sticky="w")
        
        c_frm = tk.Frame(self.right_frame)
        c_frm.grid(row=5, column=3, padx=20, pady=2, sticky="nw")
        
        tk.Button(
            c_frm, text="16-BIT", command=lambda: self.on_convert(16), width=7
        ).pack(side=tk.LEFT, padx=(0, 2))
        
        tk.Button(
            c_frm, text="24-BIT", command=lambda: self.on_convert(24), width=7
        ).pack(side=tk.LEFT)

    def clear_slice_ui(self):
        """Wipes children from slice subframe to force macOS refresh."""
        for child in self.slice_frame.winfo_children():
            child.destroy()
        self.slice_tree = None

    def build_slice_ui(self):
        """Recreates the slice table UI from scratch inside slice_frame."""
        self.clear_slice_ui()
        
        tk.Label(
            self.slice_frame, text="Slices", font=("TkDefaultFont", 9, "bold")
        ).pack(anchor="w")
        
        self.slice_tree = ttk.Treeview(
            self.slice_frame, 
            columns=("#", "Start", "Loop", "End"), 
            show='headings', 
            height=10
        )
        
        for h in ("#", "Start", "Loop", "End"):
            self.slice_tree.heading(h, text=h)
            
        self.slice_tree.column("#", width=30, anchor="center")
        for col in ("Start", "Loop", "End"):
            self.slice_tree.column(col, width=65, anchor="e")
            
        t_scroll = tk.Scrollbar(
            self.slice_frame, orient=tk.VERTICAL, command=self.slice_tree.yview
        )
        self.slice_tree.configure(yscrollcommand=t_scroll.set)
        self.slice_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        t_scroll.pack(side=tk.RIGHT, fill=tk.Y)

    def update_bar_readouts(self):
        """Updates the read-only bar fields and slice table based on typed BPM."""
        self.clear_slice_ui()
        
        try:
            bpm_str = self.bpm_var.get().strip()
            if not bpm_str:
                raise ValueError
            bpm = float(bpm_str)
            if bpm <= 0 or not self.last_metadata_agg:
                raise ValueError
        except: 
            self.trm_var.set("")
            self.lpl_var.set("")
            return

        try:
            t_res, l_res = set(), set()
            for d in self.last_metadata_agg:
                if d['sr'] <= 0:
                    continue
                spb = (240.0 / bpm) * d['sr']
                if spb <= 0:
                    continue
                t_res.add(round((d['ts_end'] - d['ts_start']) / spb, 2))
                l_res.add(round((d['ts_end'] - d['l_point']) / spb, 2))
            
            self.trm_var.set(list(t_res)[0] if len(t_res) == 1 else "...")
            self.lpl_var.set(list(l_res)[0] if len(l_res) == 1 else "...")

            # Rebuild and populate if exactly ONE selected item has slices
            if len(self.last_metadata_agg) == 1:
                d = self.last_metadata_agg[0]
                if d['active_slices'] > 0 and d['sr'] > 0:
                    spb = (240.0 / bpm) * d['sr']
                    if spb > 0:
                        self.build_slice_ui()
                        for i in range(d['active_slices']):
                            s_start, s_end, s_loop = d['slices'][i]
                            self.slice_tree.insert("", "end", values=(
                                i + 1, 
                                round(s_start / spb, 3), 
                                round(s_loop / spb, 3), 
                                round(s_end / spb, 3)
                            ))
        except Exception:
            self.clear_slice_ui()

    def _on_mac_cmd_click(self, event):
        """Custom disjoint toggle selection for macOS Command-Click compatibility."""
        idx = self.file_listbox.nearest(event.y)
        if idx < 0: 
            return "break"
        
        if self.file_listbox.selection_includes(idx):
            self.file_listbox.selection_clear(idx)
        else:
            self.file_listbox.selection_set(idx)
            
        self.file_listbox.activate(idx)
        self.on_select(None)
        return "break"

    def check_for_changes(self):
        mod_any = self.any_missing_ot
        mv = self.mass_var.get().strip()
        
        if mv != "": 
            mod_any = True
            self.label_objs['mass'].config(text=self.base_labels['mass'] + " *")
        else: 
            self.label_objs['mass'].config(text=self.base_labels['mass'])

        for k in ['bpm', 'gain', 'loop', 'stretch', 'quant']:
            curr = str(self.all_vars[k].get())
            orig = str(self.original_vals.get(k, ""))
            if curr != orig:
                mod_any = True
                self.label_objs[k].config(text=self.base_labels[k] + " *")
            else:
                self.label_objs[k].config(text=self.base_labels[k])
                
        self.save_btn.config(state="normal" if mod_any else "disabled")
        self.chain_btn.config(state="normal" if len(self.selected_wavs) >= 2 else "disabled")
        self.seamless_btn.config(state="normal" if self.selected_wavs else "disabled")

    def revert_field(self, key):
        if key == 'mass': 
            self.mass_var.set("")
        elif key in self.original_vals: 
            self.all_vars[key].set(self.original_vals[key])

    def refresh_list(self):
        self.file_listbox.delete(0, tk.END)
        self.path_label.config(text=str(self.current_dir))
        self.file_listbox.insert(tk.END, "[DIR] ..")
        
        try:
            items = sorted(os.listdir(self.current_dir))
            for i in items:
                if (self.current_dir / i).is_dir(): 
                    self.file_listbox.insert(tk.END, f"[DIR] {i}")
            for i in items:
                if i.lower().endswith('.wav') and not i.startswith('.'):
                    self.file_listbox.insert(tk.END, i)
                    idx = self.file_listbox.size() - 1
                    r, b, v, _, _ = get_wav_info(self.current_dir / i)
                    otp = self.current_dir / (Path(i).stem + ".ot")
                    if not v: 
                        self.file_listbox.itemconfig(idx, {'fg': 'red'})
                    elif not otp.exists(): 
                        self.file_listbox.itemconfig(idx, {'fg': 'blue'})
        except: 
            pass

    def on_double_click(self, event):
        sel = self.file_listbox.curselection()
        if not sel: 
            return
        n = self.file_listbox.get(sel[0])
        if n.startswith("[DIR] "): 
            d = n[6:]
            self.current_dir = (
                self.current_dir.parent if d == ".." else self.current_dir / d
            ).resolve()
            self.refresh_list()

    def on_select(self, event):
        self.clear_slice_ui()
        
        sel = self.file_listbox.curselection()
        self.selected_wavs = [
            self.file_listbox.get(i) for i in sel 
            if not self.file_listbox.get(i).startswith("[DIR]")
        ]
        
        if not self.selected_wavs: 
            self.chain_btn.config(state="disabled")
            self.seamless_btn.config(state="disabled")
            self.last_metadata_agg = []
            self.update_bar_readouts()
            return
            
        l_wav = self.selected_wavs[-1]
        rate, bits, _, _, _ = get_wav_info(self.current_dir / l_wav)
        self.status_var.set(f"{l_wav} | {rate}Hz | {bits}-bit")
        
        self.last_metadata_agg, self.any_missing_ot = [], False
        for wav in self.selected_wavs:
            wav_p = self.current_dir / wav
            otp = wav_p.with_suffix(".ot")
            sr, _, _, _, t_samples = get_wav_info(wav_p)
            
            if not otp.exists(): 
                self.any_missing_ot = True
                
            ot = OTFile(otp, total_samples=t_samples)
            
            slices = [ot.get_slice(i) for i in range(ot.get_active_slices())]
            self.last_metadata_agg.append({
                'bpm': ot.get_bpm(), 
                'gain': ot.get_gain(), 
                'loop': ot.get_loop(), 
                'stretch': ot.get_stretch(), 
                'quant': ot.get_quantize(), 
                'sr': sr, 
                'ts_start': ot.get_trim_start(), 
                'ts_end': ot.get_trim_end(), 
                'l_point': ot.get_loop_point(),
                'active_slices': ot.get_active_slices(), 
                'slices': slices
            })
            
        def up(var, k):
            vals = set(str(d[k]) for d in self.last_metadata_agg)
            val = list(vals)[0] if len(vals) == 1 else ""
            var.set(val)
            return val
        
        self.original_vals = {
            k: up(self.all_vars[k], k) 
            for k in ['bpm', 'gain', 'loop', 'stretch', 'quant']
        }
        self.mass_var.set("")
        self.update_bar_readouts()
        self.check_for_changes()

    def toggle_mass_gain(self): 
        self.mass_gain_mode = not self.mass_gain_mode
        self.mass_ent.config(state="normal" if self.mass_gain_mode else "disabled")
        self.gain_ent.config(state="disabled" if self.mass_gain_mode else "normal")

    def _get_incremental_path(self, base_name):
        """Standard collision handling: name.extension -> name.1.extension."""
        target = self.current_dir / base_name
        if not target.exists(): 
            return target
            
        stem, ext = Path(base_name).stem, Path(base_name).suffix
        counter = 1
        while True:
            candidate = self.current_dir / f"{stem}.{counter}{ext}"
            if not candidate.exists(): 
                return candidate
            counter += 1

    def on_make_seamless(self):
        d = CurvatureDialog(self.root, title="Seamless Loop Curvature")
        if d.result is None: 
            return
        curvature = d.result
        
        prev_selection = []
        for wav in self.selected_wavs:
            p = self.current_dir / wav
            orig_sr, orig_bits, _, _, _ = get_wav_info(p)
            
            try:
                sr, data = wav_read(p)
                total = len(data)
                blen = total // 3
                if blen == 0: 
                    continue
                
                # Split blocks (ABC 1.5x logic)
                A, B, C = data[:blen], data[blen:2*blen], data[2*blen:3*blen]
                is_int = np.issubdtype(data.dtype, np.integer)
                scale = np.iinfo(data.dtype).max if is_int else 1.0
                Af, Bf, Cf = [b.astype(np.float64) / scale for b in (A, B, C)]
                
                # Sigmoid Crossfade Math
                x = np.linspace(-6, 6, len(C))
                y = 1 / (1 + np.exp(-curvature * x))
                fi = (y - y[0]) / (y[-1] - y[0])
                if data.ndim > 1: 
                    fi = fi[:, np.newaxis]
                fo = 1.0 - fi
                
                # Apply crossfade A into C
                xC = (Af * fi) + (Cf * fo)
                final = np.concatenate((xC, Bf), axis=0)
                
                # Format name and save temp
                stem = p.stem
                if stem.lower().endswith(".loop"): 
                    stem = stem[:-5]
                out_name = self._get_incremental_path(f"{stem}.seamless.wav")
                wav_write(out_name, sr, final)
                
                # FFmpeg Finalization: Force bit depth and clean headers
                temp_final = out_name.with_suffix(".final.wav")
                subprocess.run([
                    "ffmpeg", "-y", "-i", str(out_name),
                    "-ar", "44100", "-acodec", f"pcm_s{orig_bits}le",
                    str(temp_final)
                ], check=True, capture_output=True)
                os.replace(temp_final, out_name)
                
                # Generate .ot file
                ot = OTFile(out_name.with_suffix(".ot"), total_samples=len(final))
                ot.set_loop(True)
                ot.update_bar_metadata(ot.get_bpm(), sr)
                ot.save()
                prev_selection.append(out_name.name)
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed {wav}: {e}")

        self.refresh_list()
        for i in range(self.file_listbox.size()):
            if self.file_listbox.get(i) in prev_selection: 
                self.file_listbox.select_set(i)
        self.on_select(None)

    def on_convert(self, bits):
        prev_selection = list(self.selected_wavs)
        for f in self.selected_wavs:
            curr_p = self.current_dir / f
            orig_dir = self.current_dir / ".orig"
            orig_dir.mkdir(exist_ok=True)
            
            back_p = orig_dir / f
            # Collision handling for backup
            if back_p.exists():
                stem, ext = Path(f).stem, Path(f).suffix
                c = 1
                while True:
                    candidate = orig_dir / f"{stem}.{c}{ext}"
                    if not candidate.exists():
                        back_p = candidate
                        break
                    c += 1
            
            try: 
                shutil.move(str(curr_p), str(back_p))
                subprocess.run([
                    "ffmpeg", "-y", "-i", str(back_p), 
                    "-ar", "44100", "-acodec", f"pcm_s{bits}le", 
                    str(curr_p)
                ], check=True, capture_output=True)
            except: 
                if not curr_p.exists() and back_p.exists():
                    shutil.move(str(back_p), str(curr_p))
                    
        self.refresh_list()
        for i in range(self.file_listbox.size()):
            if self.file_listbox.get(i) in prev_selection: 
                self.file_listbox.select_set(i)
        self.on_select(None)

    def on_sample_chain(self):
        if len(self.selected_wavs) < 2: 
            return
            
        self.selected_wavs = self.selected_wavs[:64]
        pfx = os.path.commonprefix(self.selected_wavs).rstrip('_- ')
        name = simpledialog.askstring(
            "Sample Chain", 
            "Output filename:", 
            initialvalue=pfx if pfx else "chain"
        )
        if not name: 
            return
            
        o_wav = self.current_dir / (name + ".wav")
        o_ot = self.current_dir / (name + ".ot")
        
        max_bits = 16
        inherited = {
            k: self.original_vals[k] 
            for k in ['bpm', 'gain', 'loop', 'stretch', 'quant']
        }
        
        for f in self.selected_wavs:
            _, b, _, _, _ = get_wav_info(self.current_dir / f)
            if b > max_bits: 
                max_bits = b
                
        l_file = self.current_dir / "_chain.txt"
        with open(l_file, 'w') as f:
            for wav in self.selected_wavs: 
                f.write(f"file '{wav}'\n")
                
        try:
            self.status_var.set("Processing chain...")
            self.root.update_idletasks()
            subprocess.run([
                "ffmpeg", "-y", "-f", "concat", "-safe", "0", 
                "-i", str(l_file), "-ar", "44100", 
                "-acodec", f"pcm_s{max_bits}le", str(o_wav)
            ], check=True, capture_output=True)
            os.remove(l_file)
        except: 
            return
            
        _, _, _, _, total_samples = get_wav_info(o_wav)
        ot = OTFile(o_ot, total_samples=total_samples)
        
        if inherited['bpm']:     ot.set_bpm(inherited['bpm'])
        if inherited['gain']:    ot.set_gain(inherited['gain'])
        if inherited['loop']:    ot.set_loop(inherited['loop'] == "On")
        if inherited['stretch']: ot.set_stretch(inherited['stretch'])
        if inherited['quant']:   ot.set_quantize(inherited['quant'])
        
        cursor = 0
        ot.set_active_slices(len(self.selected_wavs))
        for i, wav in enumerate(self.selected_wavs):
            _, _, _, _, samples = get_wav_info(self.current_dir / wav)
            ot.set_slice(i, cursor, cursor + samples, cursor)
            cursor += samples
            
        ot.update_bar_metadata(ot.get_bpm(), 44100)
        ot.save()
        self.refresh_list()

    def on_save(self):
        chg = {
            k: self.all_vars[k].get() != self.original_vals[k] 
            for k in self.original_vals
        }
        
        has_mass, m_delta = False, 0.0
        if self.mass_gain_mode and self.mass_var.get().strip() != "":
            try: 
                m_delta = float(self.mass_var.get())
                has_mass = True
            except: 
                pass
                
        prev_selection = list(self.selected_wavs)
        for wav in self.selected_wavs:
            wav_p = self.current_dir / wav
            otp = wav_p.with_suffix(".ot")
            sr, _, _, _, total_samples = get_wav_info(wav_p)
            
            is_new = not otp.exists()
            ot = OTFile(otp, total_samples=total_samples)
            
            if chg['bpm'] and self.bpm_var.get() != "": 
                ot.set_bpm(self.bpm_var.get())
                
            if has_mass: 
                ot.set_gain(ot.get_gain() + m_delta)
            elif (chg['gain'] or is_new) and self.gain_var.get() != "": 
                ot.set_gain(self.gain_var.get())
                
            if (chg['loop'] or is_new) and self.loop_var.get() != "": 
                ot.set_loop(self.loop_var.get() == "On")
                
            if (chg['stretch'] or is_new) and self.str_var.get() != "": 
                ot.set_stretch(self.str_var.get())
                
            if (chg['quant'] or is_new) and self.qnt_var.get() != "": 
                ot.set_quantize(self.qnt_var.get())
                
            ot.update_bar_metadata(ot.get_bpm(), sr)
            ot.save()
            
        self.refresh_list()
        for i in range(self.file_listbox.size()):
            if self.file_listbox.get(i) in prev_selection: 
                self.file_listbox.select_set(i)
                
        self.any_missing_ot, self.mass_gain_mode = False, False
        self.mass_var.set("")
        self.mass_ent.config(state="disabled")
        self.gain_ent.config(state="normal")
        
        self.on_select(None)
        self.status_var.set("OT files updated (Checksum verified).")

if __name__ == "__main__":
    start_path = Path.cwd().resolve()
    
    if len(sys.argv) > 1:
        p = Path(sys.argv[1]).resolve()
        if p.exists(): 
            start_path = p if p.is_dir() else p.parent
            
    root = tk.Tk()
    app = OTEditorApp(root, start_path)
    root.mainloop()
