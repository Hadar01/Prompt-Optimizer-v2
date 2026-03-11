#!/usr/bin/env python3
"""Evaluate a set of sample prompts and print compression & quality metrics.

Usage:
    python scripts/evaluate.py [--config configs/default.yaml]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.utils import setup_logging

_EVAL_PROMPTS = [
    # 1 – SQL queries
    (
        "Hi! I was wondering if you could help me write some SQL queries? I have "
        "a table called 'orders' with columns order_id, customer_id, amount, "
        "order_date. I need: 1) total revenue per month, 2) top 10 customers by "
        "spend, 3) average order value. Thanks so much for your help!"
    ),
    # 2 – BST implementation
    (
        "Can you please help me understand how to implement a binary search tree "
        "in Python? I need insert, delete, search, and in-order traversal. Please "
        "make it a class with clean methods. I'm a beginner so please comment the "
        "code. Thank you!"
    ),
    # 3 – Terraform VPC
    (
        "I need to write a Terraform configuration that creates an AWS VPC with "
        "two public subnets, two private subnets, an internet gateway, a NAT "
        "gateway, and proper route tables. Could you also add tags for "
        "environment and project name? I want it to be re-usable with variables. "
        "Thanks a lot!"
    ),
    # 4 – FastAPI file upload
    (
        "Hey, I'm building a REST API with FastAPI and I need an endpoint that "
        "accepts a file upload, validates that it's a PDF under 10 MB, saves it "
        "to disk with a unique filename, and returns the file path. Please add "
        "proper error handling and Pydantic response models. Thanks!"
    ),
    # 5 – Log parser
    (
        "I want to create a Python script that reads a log file, extracts all "
        "lines with ERROR or WARNING level, groups them by date, counts "
        "occurrences, and writes a summary report as a markdown file. The log "
        "format is '2024-01-15 10:30:45 [ERROR] message'. Could you please "
        "write this for me? I want good error handling too."
    ),
    # 6 – Docker multi-stage build
    (
        "I'm trying to set up a Docker multi-stage build for my Go application. "
        "The first stage should compile the binary and the second stage should "
        "use a minimal Alpine image. I also need to pass build arguments for the "
        "version number and I want the final image to run as a non-root user. "
        "Can you write the Dockerfile and explain each stage? Thanks!"
    ),
    # 7 – React state management
    (
        "Hey there! I'm working on a React application and I'm really struggling "
        "with state management. I have a shopping cart feature where users can "
        "add items, remove items, update quantities, and see the total price. "
        "Right now I'm prop drilling through five levels of components and it's "
        "getting really messy. Could you refactor this to use React Context and "
        "useReducer? I want clean separation of concerns and TypeScript types. "
        "Please show me the context provider, reducer, and a sample component."
    ),
    # 8 – GitHub Actions CI/CD
    (
        "Could you help me write a GitHub Actions workflow for my Node.js project? "
        "I need it to run on every push to main and on pull requests. It should "
        "install dependencies, run linting with ESLint, run unit tests with Jest, "
        "build the project, and if it's a push to main, deploy to AWS S3 and "
        "invalidate the CloudFront cache. I also need Slack notifications on "
        "failure. Please include proper caching for node_modules."
    ),
    # 9 – Pandas data cleaning
    (
        "I have a really messy CSV dataset with about 100,000 rows. There are "
        "duplicate rows, missing values in several columns, inconsistent date "
        "formats (some are MM/DD/YYYY, others DD-MM-YYYY), negative values in a "
        "column that should only have positives, and some text columns have "
        "extra whitespace and mixed casing. Can you write a comprehensive pandas "
        "script that cleans all of this up? I also want a summary of what was "
        "fixed. Thank you so much!"
    ),
    # 10 – JWT auth middleware
    (
        "I'm building an Express.js API and I need to implement JWT "
        "authentication middleware. The middleware should check for a Bearer "
        "token in the Authorization header, verify it, attach the decoded user "
        "to the request object, and handle expired or invalid tokens gracefully. "
        "I also need a refresh token mechanism. Can you write the middleware, "
        "the login endpoint, and the token refresh endpoint? Use TypeScript."
    ),
    # 11 – K8s deployment
    (
        "I need Kubernetes manifests for deploying a three-tier application. The "
        "app has a React frontend, a Python Flask API, and a MongoDB database. "
        "I need Deployments, Services, ConfigMaps for environment variables, a "
        "PersistentVolumeClaim for MongoDB, and an Ingress resource with TLS. "
        "The Flask API needs to auto-scale based on CPU utilization. Could you "
        "write all the YAML manifests and explain how they connect together? "
        "Please also add resource limits and readiness probes."
    ),
    # 12 – WebSocket chat
    (
        "I want to build a real-time chat application using WebSockets. The "
        "server should be in Python using the websockets library. Users should "
        "be able to join rooms, send messages that are broadcast to everyone "
        "in the room, see who's online, and get typing indicators. I also want "
        "message history stored in SQLite. Could you write both the server and "
        "a simple HTML/JavaScript client? I'm new to WebSockets so please "
        "explain the connection lifecycle too. Thanks a lot!"
    ),
    # 13 – Python decorator patterns
    (
        "I've been reading about Python decorators and I think I understand the "
        "basic concept but I keep getting confused with more advanced patterns. "
        "Could you explain and implement: a simple decorator, a decorator with "
        "arguments, a class-based decorator, a decorator that preserves the "
        "function signature, stacking multiple decorators, and a decorator "
        "for caching with TTL? I want real-world examples, not toy ones."
    ),
    # 14 – Database migration strategy
    (
        "We have a large PostgreSQL database in production and we need to add "
        "a new column to a table with 50 million rows. The column should have "
        "a default value. I'm worried about table locks and downtime. Can you "
        "explain the safest migration strategy, write the Alembic migration "
        "script, and include a rollback plan? We're using SQLAlchemy with "
        "FastAPI. I also want to understand the difference between adding "
        "a nullable column versus one with a default. Thank you!"
    ),
    # 15 – GraphQL API
    (
        "I need to set up a GraphQL API using Python and Strawberry. I have "
        "a Library system with Book, Author, and Genre models. I need queries "
        "for listing books with pagination and filtering, mutations for CRUD "
        "operations, and subscriptions for new book additions. The data is in "
        "PostgreSQL via SQLAlchemy. Could you set up the full schema, resolvers, "
        "and the FastAPI integration? I'd really appreciate proper error "
        "handling and input validation too. Thanks so much!"
    ),
    # 16 – Monitoring and alerting
    (
        "I'm setting up monitoring for our microservices architecture. We have "
        "about 12 services running in Kubernetes. I need a Prometheus "
        "configuration that scrapes metrics from all services, Grafana "
        "dashboards for request rate, error rate, and latency (RED method), "
        "and AlertManager rules for when error rate exceeds 5% or p99 latency "
        "goes above 500ms. Could you write all the config files and explain "
        "the alerting rules? We also need PagerDuty integration for critical "
        "alerts. I appreciate any help you can give!"
    ),
    # 17 – OAuth2 implementation
    (
        "I'm trying to add Google OAuth2 login to my Flask application. I need "
        "the full flow: redirect to Google, handle the callback, exchange the "
        "code for tokens, fetch user info, create or update the user in our "
        "database, and set a session cookie. I also need to handle edge cases "
        "like the user denying access or the token exchange failing. Can you "
        "write the complete implementation with proper error handling? We're "
        "using Flask-SQLAlchemy for the database. Thanks!"
    ),
    # 18 – CLI tool with subcommands
    (
        "I want to build a command-line tool in Python for managing my personal "
        "task list. It should have subcommands: add (with title, priority, and "
        "due date), list (with filters for priority and status), done (mark "
        "a task as completed), delete, and export (to JSON or CSV). Tasks "
        "should be stored in a local SQLite database. I want nice colored "
        "output with the rich library, input validation, and helpful error "
        "messages. Could you use Click for the CLI framework? Please make it "
        "installable as a pip package too. Thank you!"
    ),
    # 19 – Caching strategy
    (
        "My Django application is really slow because we're hitting the database "
        "on every request. I need to implement a caching strategy using Redis. "
        "I want to cache the results of expensive database queries, API "
        "responses, and computed values. I need cache invalidation when the "
        "underlying data changes, a cache warming strategy for popular items, "
        "and fallback behavior when Redis is down. Can you implement a caching "
        "decorator and the Redis configuration? I'm using Django REST Framework. "
        "Please show me how to handle cache stampede too. Thanks!"
    ),
    # 20 – Testing strategy
    (
        "I need help setting up a comprehensive testing strategy for my FastAPI "
        "application. I want unit tests with pytest for the business logic, "
        "integration tests for the API endpoints using TestClient, database "
        "fixtures with factory_boy, mocking external service calls with "
        "unittest.mock, and a conftest.py with shared fixtures. I also want "
        "code coverage reporting with pytest-cov and a pre-commit hook that "
        "runs the tests. Could you set up the testing infrastructure and write "
        "example tests for a user registration endpoint? Please include both "
        "happy path and error cases. Thank you so much!"
    ),
    # ── Math / Reasoning prompts ────────────────────────────────────────
    # 21 – Word problem (rate/time)
    (
        "Hey, can you help me with a math problem? A car travels from City A "
        "to City B at 60 km/h and returns at 40 km/h. The total distance is "
        "240 km one way. What is the average speed for the entire round trip? "
        "Please show your work step by step and explain why you can't just "
        "average the two speeds. Thanks!"
    ),
    # 22 – Probability
    (
        "I need some help understanding this probability question for my stats "
        "class. A bag has 8 red marbles, 5 blue marbles, and 7 green marbles. "
        "If I draw 3 marbles without replacement, what is the probability that "
        "all 3 are different colors? Please show the work using combinations "
        "and give the final answer as a fraction and decimal. Thank you!"
    ),
    # 23 – Algebra / Economics
    (
        "Hi! I'm working on a microeconomics problem. A company's total cost "
        "function is C(q) = 0.5q^2 + 10q + 200, where q is the quantity "
        "produced. The revenue function is R(q) = 50q - 0.5q^2. Can you find "
        "the profit-maximizing quantity, the maximum profit, and the break-even "
        "points? Show all calculus steps. I'd really appreciate it!"
    ),
    # 24 – Physics
    (
        "Could you please help me solve this physics problem about circular "
        "motion? A 0.5 kg ball is attached to a string and swung in a vertical "
        "circle with a radius of 1.2 meters. What is the minimum speed at the "
        "top of the circle so the string remains taut? What is the tension in "
        "the string at the bottom if the speed there is 8 m/s? Use g = 9.8 m/s^2. "
        "Please show each step. Thanks so much!"
    ),
    # 25 – General QA (biology)
    (
        "I'm studying for my biology final exam and I'm confused about the "
        "differences between mitosis and meiosis. Could you explain the key "
        "stages of each, how many daughter cells are produced, whether they "
        "are diploid or haploid, and where in the body each process occurs? "
        "A comparison table would be really helpful. Thanks a lot!"
    ),
    # 26 – General QA (history)
    (
        "Hey! Can you explain the main causes and consequences of the French "
        "Revolution? I know it started in 1789 but I'm fuzzy on the details. "
        "What were the social, economic, and political factors? What role did "
        "the Enlightenment play? How did it end and what was the legacy? "
        "I'm writing a short essay so a structured overview would be great. "
        "Thanks!"
    ),
    # 27 – Logic puzzle
    (
        "I have a logic puzzle. There are three boxes: one has only apples, "
        "one has only oranges, and one has a mix. All three labels are wrong. "
        "You can pick one fruit from one box. Which box do you pick from, and "
        "how can you figure out the correct labels for all three boxes with "
        "just one pick? Please explain your reasoning step by step."
    ),
    # 28 – Chemistry
    (
        "I need help balancing this redox reaction in acidic solution: "
        "MnO4^- + Fe^2+ → Mn^2+ + Fe^3+. Can you show the half-reaction "
        "method step by step? I need to see the oxidation half-reaction, "
        "the reduction half-reaction, balancing electrons, and the final "
        "balanced equation. Please also identify the oxidizing and reducing "
        "agents. I'm really struggling with this. Thank you!"
    ),
    # 29 – Geometry visualization
    (
        "Hi! I'm studying for the GRE and I need help with this geometry "
        "problem. A cylinder has a radius of 5 cm and a height of 12 cm. "
        "A cone is inscribed inside the cylinder so it shares the same base "
        "and height. What is the volume of the space between the cylinder "
        "and the cone? Express your answer in terms of pi and also as a "
        "decimal. Show all formulas and steps. Thanks!"
    ),
    # 30 – Summarization / condensation
    (
        "Can you summarize the key concepts of Darwin's theory of evolution by "
        "natural selection? I need the main principles: variation, inheritance, "
        "selection pressure, differential survival and reproduction, and how "
        "these lead to adaptation over time. Keep it concise but complete – "
        "I need about 150 words for a study guide. Thanks so much!"
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate prompt optimizer")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--adapter", type=str, default=None)
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)

    from src.evaluation.metrics import evaluate_batch, print_eval_table
    from src.inference.engine import PromptOptimizer

    adapter_path = Path(args.adapter) if args.adapter else None
    engine = PromptOptimizer(cfg, adapter_path=adapter_path)

    print("Generating optimised prompts for evaluation …\n")
    pairs: list[tuple[str, str]] = []
    for raw in _EVAL_PROMPTS:
        optimized = engine.optimize(raw)
        pairs.append((raw, optimized))
        print(f"  ✓ processed {len(pairs)}/{len(_EVAL_PROMPTS)}")

    results = evaluate_batch(
        pairs,
        engine.tokenizer,
        max_token_threshold=cfg.evaluation.max_token_threshold,
    )
    print()
    print_eval_table(results)


if __name__ == "__main__":
    main()
