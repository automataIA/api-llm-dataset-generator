"""
Main entry point for the Synthetic Dataset Generation Service.

Provides CLI interface for generating training datasets from API specifications.
"""

import sys
import argparse
from pathlib import Path
from loguru import logger


def main():
    """Main entry point."""
    # Configure logging immediately
    from app.core.logging_config import configure_logging
    configure_logging()

    parser = argparse.ArgumentParser(
        description="Synthetic Dataset Generation Service for FunctionGemma",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  uv run main.py generate <source> -t functiongemma -v 10    # Generate FunctionGemma dataset
  uv run main.py generate <source> -t sharegpt -v 20        # Generate ShareGPT dataset
  uv run main.py --help                                      # Show this help
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Generate command
    generate_parser = subparsers.add_parser("generate", help="Generate training dataset")
    generate_parser.add_argument("source", help="API URL or path to schema file")
    generate_parser.add_argument(
        "-v", "--variations", type=int, default=10, help="Number of template variations per operation (default: 10)"
    )
    generate_parser.add_argument(
        "-c", "--complexity", choices=["simple", "medium", "complex"], default="medium"
    )
    generate_parser.add_argument(
        "-t", "--template",
        required=True,
        choices=["functiongemma", "sharegpt"],
        help="Output format template (required): 'functiongemma' (Google FunctionGemma) or 'sharegpt' (LLaMA-Factory)"
    )
    generate_parser.add_argument(
        "-o", "--output",
        help="Output file path (default: data/datasets/dataset_{template}.jsonl)"
    )
    generate_parser.add_argument(
        "--llm-base-url",
        help="LLM service base URL (default: Ollama from settings)"
    )
    generate_parser.add_argument(
        "--model",
        help="Model name (default: mistral-nemo from settings)"
    )

    args = parser.parse_args()

    if args.command == "generate":
        import asyncio
        from app.extractors import SmartExtractor
        from app.templates.generator import QueryTemplateGenerator, generate_samples_with_arguments
        from app.templates.parameter_pool import ParameterPoolGenerator
        from app.core.validators import deduplicate_samples, add_provenance, atomic_write_jsonl
        from app.config import settings
        import json

        async def do_generate():
            # ──────────────────────────────────────────────────────────────
            # Setup LLM Configuration
            # ──────────────────────────────────────────────────────────────
            import os
            if args.llm_base_url:
                os.environ["OLLAMA_BASE_URL"] = args.llm_base_url
                logger.info(f"🔧 Using LLM service at: {args.llm_base_url}")

            model_name = args.model or settings.GENERATOR_MODEL
            logger.info(f"🤖 Using model: {model_name}")

            # ──────────────────────────────────────────────────────────────
            # STEP 1: Extract API Structure
            # ──────────────────────────────────────────────────────────────
            logger.info(f"🚀 Starting dataset generation")
            logger.info(f"📋 Step 1: Extracting API structure from {args.source}...")

            # Check if source is a file or URL
            source_path = Path(args.source)
            is_local_file = source_path.exists()
            is_direct_spec = args.source.endswith(('.json', '.yaml', '.yml'))

            if is_local_file:
                # Local file - load it directly
                logger.info(f"   📄 Loading from file: {args.source}")
                extractor = SmartExtractor(args.source)
                spec = await extractor.extract_with_fallback(
                    openapi_path=args.source,
                    force_manual=False
                )
            elif is_direct_spec:
                # URL to OpenAPI file - download and use directly
                logger.info(f"   🌐 Downloading OpenAPI spec from URL")
                extractor = SmartExtractor(args.source)
                spec = await extractor.extract_with_fallback(
                    openapi_path=args.source,
                    force_manual=False
                )
            else:
                # URL without file extension - try automatic API discovery
                logger.info(f"   🔍 Attempting API discovery...")
                extractor = SmartExtractor(args.source)
                spec = await extractor.extract_with_fallback()

            # Validate spec was extracted
            if not spec or not spec.get("paths"):
                logger.error(f"Could not extract valid API specification")
                sys.exit(1)

            from app.extractors.openapi_extractor import OpenAPIExtractor
            operations = OpenAPIExtractor.get_operations(spec)
            logger.success(f"   ✓ Found {len(operations)} operations")

            # ──────────────────────────────────────────────────────────────
            # STEP 2: Calculate Distribution
            # ──────────────────────────────────────────────────────────────
            logger.info(f"🔢 Step 2: Calculating sample distribution...")

            # Logic: We generate 'variations' templates per operation.
            # Each template produces 1 sample (1 combination).
            # Total samples = num_operations * variations
            
            num_operations = len(operations)
            templates_per_op = args.variations
            combinations_per_template = 1
            samples_per_op = templates_per_op * combinations_per_template

            expected_total_samples = num_operations * samples_per_op

            logger.info(f"   Operations: {num_operations}")
            logger.info(f"   Variations per operation: {args.variations}")
            logger.info(f"   Total expected samples: {expected_total_samples}")

            # ──────────────────────────────────────────────────────────────
            # STEP 3: Generate Parameter Pools (LLM)
            # ──────────────────────────────────────────────────────────────
            logger.info(f"💰 Step 3: Generating parameter value pools via LLM...")

            try:
                pool_gen = ParameterPoolGenerator(model_name=model_name)
                params_pool = await pool_gen.generate(spec)

                # Validate pools
                total_params = sum(len(pool) for pool in params_pool.values()) if params_pool else 0
                logger.success(f"   ✓ Generated pools for {len(params_pool) if params_pool else 0} operations")
                logger.success(f"   ✓ Total parameter values: {total_params}")

            except RuntimeError as e:
                logger.error(f"{e}")
                logger.info("Make sure Ollama is running:")
                logger.info("   ollama serve")
                logger.info(f"And model is available:")
                logger.info(f"   ollama pull {model_name.replace('ollama:', '')}")
                sys.exit(1)

            # ──────────────────────────────────────────────────────────────
            # STEP 4: Generate Templates (LLM)
            # ──────────────────────────────────────────────────────────────
            logger.info(f"📝 Step 4: Generating query templates via LLM...")

            template_gen = QueryTemplateGenerator(params_pool=params_pool, model_name=model_name)

            try:
                templates = await template_gen.generate_from_openapi_async(
                    spec,
                    num_variations=templates_per_op,
                    use_llm=True
                )

                # Validate templates
                total_templates = sum(len(t) for t in templates.values()) if templates else 0
                logger.success(f"   ✓ Generated {total_templates} templates across {len(templates) if templates else 0} operations")

            except Exception as e:
                logger.warning(f"Template generation failed: {e}")
                logger.warning("   Falling back to static templates...")
                templates = template_gen.generate_from_openapi(
                    spec,
                    num_variations=templates_per_op
                )

            # ──────────────────────────────────────────────────────────────
            # STEP 5: Generate Combinations (Algorithmic)
            # ──────────────────────────────────────────────────────────────
            logger.info(f"🎲 Step 5: Generating random combinations...")

            samples = []

            for op_id, op_templates in templates.items():
                # Generate samples with tracked arguments
                op_samples = generate_samples_with_arguments(
                    templates=op_templates,
                    params_pool=params_pool,
                    operation_id=op_id,
                    openapi_spec=spec,
                    num_samples=samples_per_op
                )

                # Add complexity field to each sample
                for sample in op_samples:
                    sample["complexity"] = args.complexity

                samples.extend(op_samples)
                logger.debug(f"   ✓ {op_id}: {len(op_samples)} samples")

            logger.success(f"   ✓ Generated {len(samples)} total samples")

            # ──────────────────────────────────────────────────────────────
            # STEP 6: Deduplicate and Add Provenance
            # ──────────────────────────────────────────────────────────────
            logger.info(f"🔄 Step 6: Processing samples...")

            original_count = len(samples)
            samples = deduplicate_samples(samples)
            samples = add_provenance(samples, source=str(args.source), model=model_name)

            if len(samples) < original_count:
                logger.info(f"   ✓ Removed {original_count - len(samples)} duplicates")
            logger.success(f"   ✓ Added provenance metadata")

            # ──────────────────────────────────────────────────────────────
            # STEP 7: Transform to Output Format
            # ──────────────────────────────────────────────────────────────
            logger.info(f"🎨 Step 7: Transforming to {args.template} format...")

            from app.templates.template_loader import TemplateLoader
            from app.templates.template_transformer import TemplateTransformer

            # Load pydantic_model from template for validation
            pydantic_model = None

            try:
                loader = TemplateLoader()
                template = loader.load_template(args.template)
                transformer = TemplateTransformer(template, openapi_spec=spec)

                # Load validation model if specified in template
                if template.validation_model:
                    from app.templates import output_schemas
                    pydantic_model = getattr(output_schemas, template.validation_model, None)
                    if pydantic_model:
                        logger.info(f"   ℹ️  Using validation model: {template.validation_model}")
                    else:
                        logger.warning(f"   ⚠️  Warning: Validation model '{template.validation_model}' not found in output_schemas")

                # Transform each sample
                transformed_samples = []
                failed_transforms = 0

                for sample in samples:
                    try:
                        transformed = transformer.transform(sample)
                        transformed_samples.append(transformed)
                    except Exception as e:
                        failed_transforms += 1
                        if failed_transforms <= 3:  # Show first 3 errors only
                            logger.warning(f"   ⚠️  Transform failed: {e}")

                samples = transformed_samples

                if failed_transforms > 0:
                    logger.warning(f"   ⚠️  Failed to transform {failed_transforms} samples")
                logger.success(f"   ✓ Transformed {len(samples)} samples to {template.name} format")

            except FileNotFoundError as e:
                logger.error(f"{e}")
                logger.info("Valid templates: functiongemma, sharegpt")
                sys.exit(1)
            except Exception as e:
                logger.error(f"Transformation failed: {e}")
                sys.exit(1)

            # ──────────────────────────────────────────────────────────────
            # STEP 8: Validate and Save Dataset
            # ──────────────────────────────────────────────────────────────
            logger.info(f"💾 Step 8: Validating and saving dataset...")

            # Determine output path
            if args.output:
                dataset_path = Path(args.output)
            else:
                # Auto-generate path based on template name
                dataset_path = Path(f"data/datasets/dataset_{args.template}.jsonl")

            written = atomic_write_jsonl(dataset_path, samples, validate=True, pydantic_model=pydantic_model)

            if written < len(samples):
                logger.warning(f"   ⚠️  Validation failed for {len(samples) - written} samples")

            logger.success(f"✅ SUCCESS!")
            logger.info(f"   Generated: {written} samples")
            logger.info(f"   Format: {args.template}")
            logger.info(f"   Output: {dataset_path}")

            # Show sample output
            if samples and len(samples) > 0:
                logger.info(f"📊 Sample preview (first sample):")
                import json
                logger.info(json.dumps(samples[0], indent=2, ensure_ascii=False)[:500] + "...")

        asyncio.run(do_generate())
    else:
        # No command specified, show help
        parser.print_help()


if __name__ == "__main__":
    main()
