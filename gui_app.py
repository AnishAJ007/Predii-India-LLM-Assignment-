
# encoding: utf-8
"""
Vehicle Specification Extraction - GUI Application

A simple tkinter-based graphical user interface for extracting vehicle
specifications from service manuals using RAG and LLM.
"""

import sys
import io
import os
import logging
import threading
import json
import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext, messagebox
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Force UTF-8 encoding for stdout/stderr on Windows
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    try:
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Load environment variables
load_dotenv()

# Import the extraction pipeline
try:
    # Add project root to path if needed
    current_dir = Path(__file__).parent
    if str(current_dir) not in sys.path:
        sys.path.append(str(current_dir))
    
    from src.extractor import extract_for_query
    import chromadb
except ImportError as e:
    logger.critical(f"Error importing modules: {e}")
    messagebox.showerror("Import Error", f"Failed to import required modules: {e}\nPlease ensure dependencies are installed.")
    sys.exit(1)


class VehicleSpecExtractorGUI:
    """GUI Application for Vehicle Specification Extraction"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Vehicle Specification Extractor")
        self.root.geometry("1000x800")
        self.root.minsize(800, 600)
        
        # State variables
        self.manual_path = tk.StringVar()
        self.collection: Optional[chromadb.Collection] = None
        self.is_processing = False
        
        # Check configuration
        self._check_config()
        
        self.setup_ui()
        
    def _check_config(self):
        """Check if necessary environment variables are set"""
        if not os.getenv("OPENROUTER_API_KEY"):
            messagebox.showwarning(
                "Configuration Warning", 
                "OPENROUTER_API_KEY not found in environment variables.\n"
                "Please configure your .env file before using the application."
            )
        
    def setup_ui(self):
        """Setup the user interface"""
        # Main container with padding
        main_frame = ttk.Frame(self.root, padding="15")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Header
        header_frame = ttk.Frame(main_frame)
        header_frame.pack(fill=tk.X, pady=(0, 20))
        
        title_label = ttk.Label(
            header_frame, 
            text="Vehicle Specification Extractor",
            font=('Segoe UI', 18, 'bold')
        )
        title_label.pack(side=tk.LEFT)
        
        # File Selection Area
        file_frame = ttk.LabelFrame(main_frame, text="1. Service Manual Selection", padding="10")
        file_frame.pack(fill=tk.X, pady=(0, 15))
        
        entry_frame = ttk.Frame(file_frame)
        entry_frame.pack(fill=tk.X)
        
        ttk.Label(entry_frame, text="Path:").pack(side=tk.LEFT, padx=(0, 5))
        
        file_entry = ttk.Entry(entry_frame, textvariable=self.manual_path, state='readonly')
        file_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        
        browse_btn = ttk.Button(entry_frame, text="Browse...", command=self.browse_file)
        browse_btn.pack(side=tk.LEFT)
        
        # Query Area
        query_frame = ttk.LabelFrame(main_frame, text="2. Specification Query", padding="10")
        query_frame.pack(fill=tk.X, pady=(0, 15))
        
        ttk.Label(query_frame, text="What specification matches your needs?").pack(anchor=tk.W, pady=(0, 5))
        
        self.query_entry = ttk.Entry(query_frame, font=('Segoe UI', 10))
        self.query_entry.pack(fill=tk.X, pady=(0, 10))
        self.query_entry.bind('<Return>', lambda e: self.extract_specs())
        
        # Example Examples
        ex_frame = ttk.Frame(query_frame)
        ex_frame.pack(fill=tk.X)
        
        ttk.Label(ex_frame, text="Try: ", font=('Segoe UI', 9, 'bold'), foreground='#555').pack(side=tk.LEFT)
        
        examples = [
            "Torque for brake caliper bolts",
            "Engine oil capacity",
            "Wheel nut torque"
        ]
        
        for ex in examples:
            btn = ttk.Label(
                ex_frame, 
                text=ex,
                foreground="blue",
                cursor="hand2", 
                font=('Segoe UI', 9, 'underline')
            )
            btn.pack(side=tk.LEFT, padx=10)
            btn.bind("<Button-1>", lambda e, x=ex: self.set_query(x))
            
        # Action Area
        action_frame = ttk.Frame(main_frame)
        action_frame.pack(fill=tk.X, pady=(0, 15))
        
        self.extract_btn = ttk.Button(
            action_frame,
            text="Extract Specifications",
            command=self.extract_specs,
            style='Accent.TButton'
        )
        self.extract_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        self.clear_btn = ttk.Button(
            action_frame,
            text="Clear Output",
            command=self.clear_results
        )
        self.clear_btn.pack(side=tk.LEFT)
        
        # Progress Bar
        self.progress = ttk.Progressbar(main_frame, mode='indeterminate')
        
        # Results Area
        results_frame = ttk.LabelFrame(main_frame, text="3. Extraction Results", padding="10")
        results_frame.pack(fill=tk.BOTH, expand=True)
        
        self.results_text = scrolledtext.ScrolledText(
            results_frame,
            wrap=tk.WORD,
            font=('Consolas', 10),
            padx=10,
            pady=10
        )
        self.results_text.pack(fill=tk.BOTH, expand=True)
        
        # Status Bar
        self.status_var = tk.StringVar(value="Ready")
        status_bar = ttk.Label(
            main_frame,
            textvariable=self.status_var,
            relief=tk.SUNKEN,
            anchor=tk.W,
            padding=(5, 2)
        )
        status_bar.pack(fill=tk.X, pady=(5, 0))
        
        # Styles
        style = ttk.Style()
        style.configure('Accent.TButton', font=('Segoe UI', 10, 'bold'))
        
    def browse_file(self):
        """Open file dialog to select service manual"""
        filename = filedialog.askopenfilename(
            title="Select Service Manual",
            filetypes=[
                ("Supported files", "*.txt;*.pdf"),
                ("Text files", "*.txt"),
                ("PDF files", "*.pdf"),
                ("All files", "*.*")
            ],
            initialdir=os.path.join(os.getcwd(), 'data') if os.path.exists('data') else os.getcwd()
        )
        
        if filename:
            self.manual_path.set(filename)
            self.collection = None  # Reset collection when new file selected
            self.status_var.set(f"Selected: {Path(filename).name}")
            logger.info(f"Selected file: {filename}")
            
    def set_query(self, query: str):
        """Set query from example"""
        self.query_entry.delete(0, tk.END)
        self.query_entry.insert(0, query)
        
    def clear_results(self):
        """Clear results text area"""
        self.results_text.delete(1.0, tk.END)
        self.status_var.set("Results cleared.")
        
    def extract_specs(self):
        """Extract specifications (run in background thread)"""
        # Validate inputs
        path = self.manual_path.get()
        if not path:
            messagebox.showwarning("Input Required", "Please select a service manual file first.")
            return
            
        if not os.path.exists(path):
             messagebox.showerror("File Error", f"The file '{path}' does not exist.")
             return
            
        query = self.query_entry.get().strip()
        if not query:
            messagebox.showwarning("Input Required", "Please enter a query.")
            return
            
        if self.is_processing:
            return
        
        # Run extraction in background thread
        threading.Thread(target=self._run_extraction, args=(path, query), daemon=True).start()
        
    def _run_extraction(self, path: str, query: str):
        """Background thread for extraction"""
        self.is_processing = True
        self.root.after(0, self._update_ui_start)
        
        try:
            logger.info("Starting extraction...")
            result = extract_for_query(
                input_path=path,
                query=query,
                collection=self.collection
            )
            
            # Save collection for reuse
            self.collection = result.get('collection')
            
            # Update results
            self.root.after(0, self._display_results, result)
            
        except Exception as e:
            logger.error(f"Extraction failed: {e}")
            self.root.after(0, self._display_error, str(e))
        
        finally:
            self.is_processing = False
            self.root.after(0, self._update_ui_end)
    
    def _update_ui_start(self):
        """Update UI when processing starts"""
        self.extract_btn.config(state='disabled')
        self.progress.pack(fill=tk.X, pady=(0, 10), before=self.results_text.master)
        self.progress.start(10)
        self.status_var.set("Processing... This may take a moment.")
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(tk.END, "Processing... Please wait.\n")
        
    def _update_ui_end(self):
        """Update UI when processing ends"""
        self.extract_btn.config(state='normal')
        self.progress.stop()
        self.progress.pack_forget()
        
    def _display_results(self, result):
        """Display extraction results"""
        specs = result.get('extracted_specs', [])
        
        self.results_text.delete(1.0, tk.END)
        
        # Config tags
        self.results_text.tag_config('query', background='#f0f0f0', font=('Consolas', 10, 'italic'))
        self.results_text.tag_config('header', font=('Consolas', 11, 'bold'), foreground='#2c3e50')
        self.results_text.tag_config('success', foreground='green')
        self.results_text.tag_config('warning', foreground='orange')
        
        # Header info
        self.results_text.insert(tk.END, f"Query: {result['query']}\n\n", 'query')
        
        if specs:
            self.results_text.insert(tk.END, f"Found {len(specs)} specification(s):\n", 'success')
            self.results_text.insert(tk.END, "-" * 50 + "\n")
            
            for spec in specs:
                self.results_text.insert(tk.END, f"Component: {spec.get('component', 'Unknown')}\n")
                self.results_text.insert(tk.END, f"Spec Type: {spec.get('spec_type', 'N/A')}\n")
                self.results_text.insert(tk.END, f"Value:     {spec.get('value', 'N/A')} {spec.get('unit', '')}\n")
                self.results_text.insert(tk.END, "-" * 50 + "\n")
            
            self.results_text.insert(tk.END, "\nRaw JSON:\n", 'header')
            self.results_text.insert(tk.END, json.dumps(specs, indent=2))
            
            self.status_var.set(f"Completed. Found {len(specs)} specs.")
        else:
            self.results_text.insert(tk.END, "No specifications extracted.\n", 'warning')
            self.results_text.insert(tk.END, "\nPossible reasons:\n")
            self.results_text.insert(tk.END, "- The info is not in the manual\n")
            self.results_text.insert(tk.END, "- The query was interpretted incorrectly\n")
            self.results_text.insert(tk.END, "- The LLM failed to identify the pattern\n")
            
            self.status_var.set("Completed with no results.")
            
    def _display_error(self, error_msg: str):
        """Display error message"""
        self.results_text.delete(1.0, tk.END)
        self.results_text.tag_config('error', foreground='red', font=('Consolas', 11, 'bold'))
        
        self.results_text.insert(tk.END, "ERROR VOCCURRED\n", 'error')
        self.results_text.insert(tk.END, "-" * 50 + "\n")
        self.results_text.insert(tk.END, f"{error_msg}\n")
        
        self.status_var.set("Error occurred.")


def main():
    """Main entry point"""
    root = tk.Tk()
    try:
        # Try to enable high DPI scaling on Windows
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
        
    app = VehicleSpecExtractorGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
