"""
================================================================================
MASTER EXECUTION SCRIPT
Comprehensive Model Comparison Framework - Complete Pipeline
================================================================================

This script orchestrates the entire model comparison workflow:
  1. Pre-flight validation
  2. Feature extraction & model training
  3. Visualization & analysis
  4. Results summary

Run with: python run_complete_comparison.py

================================================================================
"""

import os
import sys
import subprocess
import json
import logging
from datetime import datetime
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/complete_comparison.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ============================================================================
# MASTER EXECUTOR
# ============================================================================

class ComparisonPipeline:
    """Master execution pipeline"""
    
    def __init__(self):
        self.start_time = datetime.now()
        self.results = {}
        self.errors = []
        self.warnings = []
        
        # Create output directories
        os.makedirs('logs', exist_ok=True)
        os.makedirs('results/model_comparison', exist_ok=True)
    
    def print_header(self, text):
        """Print formatted header"""
        logger.info("")
        logger.info("="*80)
        logger.info(text.center(80))
        logger.info("="*80)
    
    def print_section(self, text):
        """Print formatted section"""
        logger.info("")
        logger.info("-"*80)
        logger.info(text)
        logger.info("-"*80)
    
    def run_validation(self):
        """Step 1: Run pre-flight validation"""
        
        self.print_header("STEP 1: PRE-FLIGHT VALIDATION")
        
        logger.info("\nRunning validation checks...")
        
        try:
            import validate_model_comparison
            
            validator = validate_model_comparison.PreFlightValidation()
            all_passed = validator.run_all_checks()
            
            if all_passed:
                logger.info("\n✓ All validation checks PASSED")
                self.results['validation'] = 'PASSED'
                return True
            else:
                logger.error("\n✗ Some validation checks FAILED")
                logger.error("Please fix issues before proceeding")
                self.results['validation'] = 'FAILED'
                return False
        
        except Exception as e:
            logger.error(f"Validation error: {e}")
            self.errors.append(f"Validation failed: {e}")
            self.results['validation'] = 'ERROR'
            return False
    
    def run_statistics(self):
        """Display data statistics"""
        
        self.print_section("Data Statistics & Runtime Estimation")
        
        try:
            import validate_model_comparison
            
            validate_model_comparison.DataStatistics.analyze_dataset()
            validate_model_comparison.DataStatistics.estimate_runtime()
            validate_model_comparison.ConfigurationCheck.display_configuration()
            
        except Exception as e:
            logger.warning(f"Could not display statistics: {e}")
    
    def run_comparison(self):
        """Step 2: Run comprehensive model comparison"""
        
        self.print_header("STEP 2: COMPREHENSIVE MODEL COMPARISON")
        
        logger.info("\nTraining 10 models (this may take 15-25 minutes on CPU)...")
        logger.info("For faster execution, set 'device': 'cuda' in CONFIG if GPU available")
        
        try:
            import comprehensive_model_comparison
            
            comprehensive_model_comparison.main()
            
            logger.info("\n✓ Model comparison COMPLETE")
            self.results['comparison'] = 'COMPLETE'
            return True
        
        except Exception as e:
            logger.error(f"\n✗ Model comparison FAILED: {e}")
            self.errors.append(f"Comparison failed: {e}")
            self.results['comparison'] = 'FAILED'
            return False
    
    def run_visualization(self):
        """Step 3: Generate visualizations"""
        
        self.print_header("STEP 3: VISUALIZATION & ANALYSIS")
        
        logger.info("\nGenerating plots and detailed analysis...")
        
        try:
            import visualize_model_comparison
            
            visualizer = visualize_model_comparison.ModelComparisonVisualizer(
                'results/model_comparison',
                'results/model_comparison/plots'
            )
            
            logger.info("\nGenerating visualizations...")
            visualizer.generate_all_visualizations()
            
            logger.info("\nGenerating detailed analysis...")
            analyzer = visualize_model_comparison.DetailedAnalysis('results/model_comparison')
            analyzer.generate_detailed_report()
            
            logger.info("\n✓ Visualization & analysis COMPLETE")
            self.results['visualization'] = 'COMPLETE'
            return True
        
        except Exception as e:
            logger.error(f"\n✗ Visualization FAILED: {e}")
            self.warnings.append(f"Visualization failed: {e}")
            self.results['visualization'] = 'WARNING'
            return False
    
    def display_results_summary(self):
        """Display final results summary"""
        
        self.print_header("RESULTS SUMMARY")
        
        # Load and display results
        csv_candidates = [
            'results/model_comparison.csv',
            'results/model_comparison/model_comparison.csv'
        ]
        csv_path = next((p for p in csv_candidates if os.path.exists(p)), None)
        
        if csv_path:
            import pandas as pd
            
            df = pd.read_csv(csv_path)
            
            logger.info("\nModel Comparison Results:")
            logger.info("-"*80)
            logger.info(df.to_string(index=False))
            logger.info("-"*80)
            
            # Find best model
            if 'F1' in df.columns:
                best_idx = df['F1'].idxmax()
                best_metric = 'F1-Score'
            elif 'f1' in df.columns:
                best_idx = df['f1'].idxmax()
                best_metric = 'F1-Score'
            elif 'accuracy' in df.columns:
                best_idx = df['accuracy'].idxmax()
                best_metric = 'Accuracy'
            elif 'Accuracy' in df.columns:
                best_idx = df['Accuracy'].idxmax()
                best_metric = 'Accuracy'
            else:
                best_idx = 0
                best_metric = 'First metric'
            
            best_model = df.iloc[best_idx]
            
            logger.info(f"\n✓ BEST MODEL: {best_model['Model']}")
            logger.info(f"  {best_metric}: {best_model.iloc[1]:.4f}")
        
        else:
            logger.warning("Results CSV not found")
    
    def display_output_files(self):
        """Display generated files"""
        
        self.print_section("Generated Output Files")
        
        output_dir = 'results'
        
        if os.path.exists(output_dir):
            logger.info(f"\nOutput directory: {output_dir}/")
            
            # List files
            for root, dirs, files in os.walk(output_dir):
                level = root.replace(output_dir, '').count(os.sep)
                indent = ' ' * 2 * level
                rel_path = os.path.basename(root)
                
                if level == 0:
                    logger.info(f"{indent}results/")
                else:
                    logger.info(f"{indent}{rel_path}/")
                
                subindent = ' ' * 2 * (level + 1)
                for file in sorted(files):
                    size_mb = os.path.getsize(os.path.join(root, file)) / (1024*1024)
                    if size_mb < 0.1:
                        size_str = f"{os.path.getsize(os.path.join(root, file))} bytes"
                    else:
                        size_str = f"{size_mb:.2f} MB"
                    logger.info(f"{subindent}├─ {file} ({size_str})")
        
        logger.info("\nKey Files:")
        logger.info("  • model_comparison.csv - Results table")
        logger.info("  • final_report.txt - Final research report")
        logger.info("  • detailed_analysis.txt - Detailed analysis")
        logger.info("  • plots/*.png - Visualization plots")
    
    def display_next_steps(self):
        """Display next steps"""
        
        self.print_section("Next Steps")
        
        logger.info("""
1. REVIEW RESULTS:
   📊 Open: results/model_comparison/model_comparison.csv
   📝 Read: results/model_comparison/summary_report.txt
   📈 View: results/model_comparison/plots/

2. ANALYZE FINDINGS:
   • Which model performs best?
   • Deep learning vs classical ML?
   • Any unexpected results?

3. USE IN YOUR PAPER:
   • Include methodology
   • Add best model results
   • Insert visualization plots
   • Add to appendices

4. CONSIDER NEXT STEPS:
   • Train ensemble model
   • Fine-tune top performer
   • Cross-validation
   • Additional datasets

5. ARCHIVE & SHARE:
   • Backup results folder
   • Document configuration
   • Version control code
   • Enable reproducibility

For more information:
   • See: COMPREHENSIVE_WORKFLOW_README.md
   • See: MODEL_COMPARISON_GUIDE.py
   • See: QUICK_REFERENCE.txt
""")
    
    def print_execution_summary(self):
        """Print execution summary"""
        
        self.print_header("EXECUTION SUMMARY")
        
        # Calculate elapsed time
        elapsed = datetime.now() - self.start_time
        minutes = elapsed.total_seconds() / 60
        
        logger.info(f"\n✓ EXECUTION COMPLETE!")
        logger.info(f"  Total time: {minutes:.1f} minutes")
        
        # Results summary
        logger.info("\nStep Results:")
        for step, result in self.results.items():
            status_icon = "✓" if result == "COMPLETE" or result == "PASSED" else "⚠" if result == "WARNING" else "✗"
            logger.info(f"  {status_icon} {step.replace('_', ' ').title()}: {result}")
        
        # Errors
        if self.errors:
            logger.error(f"\n✗ {len(self.errors)} Error(s):")
            for error in self.errors:
                logger.error(f"  • {error}")
        
        logger.info("\n" + "="*80)
        if not self.errors:
            logger.info("All steps completed successfully!".center(80))
        else:
            logger.info("Completed with warnings. Check log for details.".center(80))
        logger.info("="*80)
    
    def run_pipeline(self, skip_validation=False):
        """Run complete pipeline"""
        
        logger.info("="*80)
        logger.info("COMPREHENSIVE MODEL COMPARISON PIPELINE".center(80))
        logger.info("="*80)
        logger.info(f"Start Time: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Step 1: Validation
        if not skip_validation:
            if not self.run_validation():
                logger.error("\n" + "="*80)
                logger.error("VALIDATION FAILED - Cannot proceed")
                logger.error("="*80)
                return False
            
            self.run_statistics()
        
        else:
            logger.info("Skipping validation (--skip-validation)")
        
        # Step 2: Comparison
        logger.info("\n")
        if not self.run_comparison():
            logger.error("\n" + "="*80)
            logger.error("COMPARISON FAILED")
            logger.error("="*80)
            return False
        
        # Step 3: Visualization
        logger.info("\n")
        self.run_visualization()
        
        # Summary
        logger.info("\n")
        self.display_results_summary()
        
        logger.info("\n")
        self.display_output_files()
        
        logger.info("\n")
        self.display_next_steps()
        
        logger.info("\n")
        self.print_execution_summary()
        
        return True

# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

def parse_arguments():
    """Parse command line arguments"""
    
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Comprehensive Model Comparison Framework',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_complete_comparison.py                # Full pipeline
  python run_complete_comparison.py --skip-validation  # Skip checks
  python run_complete_comparison.py --help         # Show this help

Output: results/model_comparison/
Logs: logs/complete_comparison.log
        """
    )
    
    parser.add_argument(
        '--skip-validation',
        action='store_true',
        help='Skip pre-flight validation (not recommended)'
    )
    
    parser.add_argument(
        '--validation-only',
        action='store_true',
        help='Run only validation and statistics'
    )
    
    parser.add_argument(
        '--comparison-only',
        action='store_true',
        help='Run only model comparison (skip validation)'
    )
    
    parser.add_argument(
        '--visualization-only',
        action='store_true',
        help='Run only visualization (assumes comparison already done)'
    )
    
    return parser.parse_args()

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main entry point"""
    
    args = parse_arguments()
    
    # Create pipeline
    pipeline = ComparisonPipeline()
    
    try:
        # Determine operation mode
        if args.validation_only:
            logger.info("MODE: Validation Only\n")
            pipeline.run_validation()
            pipeline.run_statistics()
        
        elif args.comparison_only:
            logger.info("MODE: Comparison Only (skipping validation)\n")
            pipeline.run_comparison()
        
        elif args.visualization_only:
            logger.info("MODE: Visualization Only (assuming comparison done)\n")
            pipeline.run_visualization()
        
        else:
            logger.info("MODE: Complete Pipeline\n")
            success = pipeline.run_pipeline(skip_validation=args.skip_validation)
            
            if not success:
                sys.exit(1)
    
    except KeyboardInterrupt:
        logger.info("\n" + "="*80)
        logger.info("Pipeline interrupted by user")
        logger.info("="*80)
        sys.exit(1)
    
    except Exception as e:
        logger.error(f"\n" + "="*80)
        logger.error(f"Fatal error: {e}")
        logger.error("="*80)
        import traceback
        logger.error(traceback.format_exc())
        sys.exit(1)

if __name__ == '__main__':
    main()
