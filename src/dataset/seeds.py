"""High-quality seed examples for token-compression fine-tuning.

Each example is a dict with:
    instruction – a sloppy, verbose user prompt
    output      – a concise, token-compressed, structured prompt
"""

from __future__ import annotations

SEED_EXAMPLES: list[dict[str, str]] = [
    # ── Coding & Debugging ──────────────────────────────────────────────
    {
        "instruction": (
            "Hey, so I've been trying to write a Python script that reads a CSV "
            "file and then groups the rows by a specific column, and then for each "
            "group it calculates the average of another numeric column. I keep "
            "getting errors and I'm not sure what I'm doing wrong. Could you "
            "please help me write something that works? Also it would be nice if "
            "you could use pandas because I heard that's the best library for "
            "this kind of thing. Thanks so much!"
        ),
        "output": (
            "Role: Python developer\n"
            "Task: Read CSV → group by column → compute per-group mean of numeric column.\n"
            "Requirements: Use pandas; accept column names as parameters; handle missing values.\n"
            "Output: Complete, runnable Python function with example usage."
        ),
    },
    {
        "instruction": (
            "I have a JavaScript function that's supposed to debounce user input "
            "in a search box but it fires on every keystroke instead. I think it "
            "might be something to do with closures or maybe the way I'm using "
            "setTimeout? I've been Googling for hours and trying different things "
            "but nothing works. Can you please help me fix this? I'd really "
            "appreciate it if you could explain what's going wrong too."
        ),
        "output": (
            "Role: JS/front-end engineer\n"
            "Task: Debug a debounce function for search-box input.\n"
            "Likely issue: stale closure or missing clearTimeout.\n"
            "Constraints: Vanilla JS; explain root cause; provide corrected debounce implementation.\n"
            "Output: Fixed function + brief explanation."
        ),
    },
    # ── Data Analysis & Formatting ──────────────────────────────────────
    {
        "instruction": (
            "Hi there! I have a really large JSON file that contains sales data "
            "for the past year. Each record has fields like date, product_id, "
            "quantity, and price. I need to convert this into a clean Excel "
            "spreadsheet with a summary sheet that shows total revenue per month "
            "and another sheet with the raw data sorted by date. Could you write "
            "me a Python script to do this? I'd prefer if you use openpyxl or "
            "xlsxwriter. Oh and please make sure the dates are formatted nicely. "
            "Thank you!"
        ),
        "output": (
            "Role: Data engineer\n"
            "Task: JSON → Excel workbook with two sheets.\n"
            "Sheet 1: Raw data sorted by date (formatted dates).\n"
            "Sheet 2: Monthly revenue summary (sum of quantity×price per month).\n"
            "Libraries: pandas + openpyxl.\n"
            "Input fields: date, product_id, quantity, price.\n"
            "Output: Runnable Python script; handle large files efficiently."
        ),
    },
    # ── Logical Reasoning & Math ────────────────────────────────────────
    {
        "instruction": (
            "I'm struggling with a dynamic programming problem. The problem says "
            "given a list of positive integers, find the longest increasing "
            "subsequence. I know there's an O(n^2) DP solution and an O(n log n) "
            "solution with binary search. Could you please explain both approaches "
            "step by step and then write Python implementations for each? I want "
            "to really understand how the state transition works in the DP table. "
            "If you could also include time and space complexity analysis that "
            "would be amazing."
        ),
        "output": (
            "Role: Algorithm tutor\n"
            "Task: Explain & implement Longest Increasing Subsequence (LIS).\n"
            "Cover:\n"
            "1. O(n²) DP – state definition, recurrence, code.\n"
            "2. O(n log n) patience-sorting approach – code.\n"
            "For each: time & space complexity.\n"
            "Language: Python. Include comments on state transitions."
        ),
    },
    # ── General Q&A & Summarization ─────────────────────────────────────
    {
        "instruction": (
            "Can you please summarize the key differences between REST and "
            "GraphQL APIs? I've read a bunch of articles but I'm still confused "
            "about when to use which one. It would be great if you could give me "
            "a comparison table and maybe some real-world scenarios where one is "
            "clearly better than the other. Also I'd love to know about any "
            "performance trade-offs and how things like caching work differently "
            "between the two. Thank you so much for your help!"
        ),
        "output": (
            "Task: Compare REST vs GraphQL.\n"
            "Format: Comparison table + scenario recommendations.\n"
            "Cover: data fetching, over/under-fetching, caching strategies, "
            "performance trade-offs, tooling maturity.\n"
            "Include 2–3 concrete scenarios with a clear recommendation each."
        ),
    },
    # ── Professional Writing ────────────────────────────────────────────
    {
        "instruction": (
            "I need to write a professional email to a potential client about our "
            "new SaaS product launch. The product is a project management tool "
            "targeted at mid-size tech companies. I want the email to sound "
            "professional but not too stiff, and it should highlight three key "
            "features: real-time collaboration, AI-powered task prioritization, "
            "and seamless integration with existing tools like Slack and Jira. "
            "Could you draft this for me? Keep it concise, maybe 150-200 words. "
            "Thanks!"
        ),
        "output": (
            "Role: B2B copywriter\n"
            "Task: Draft client outreach email for SaaS launch.\n"
            "Product: Project-management tool for mid-size tech companies.\n"
            "Highlight: (1) real-time collaboration, (2) AI task prioritization, "
            "(3) Slack/Jira integration.\n"
            "Tone: Professional, approachable.\n"
            "Length: 150–200 words."
        ),
    },
    # ── DevOps / Infrastructure ─────────────────────────────────────────
    {
        "instruction": (
            "I'm trying to set up a Docker Compose configuration for a web "
            "application that has a React frontend, a FastAPI backend, a "
            "PostgreSQL database, and a Redis cache. I want the services to be "
            "on the same network, with environment variables for database "
            "credentials, and I need persistent volumes for the database. Could "
            "you also add health checks and restart policies? I've never really "
            "done this before so please make it complete and well-commented. "
            "Thanks a lot!"
        ),
        "output": (
            "Task: Write docker-compose.yml.\n"
            "Services: React (frontend), FastAPI (backend), PostgreSQL, Redis.\n"
            "Requirements: shared network; env-vars for DB creds; persistent volume for Postgres; "
            "health checks on all services; restart: unless-stopped.\n"
            "Output: Complete, annotated docker-compose.yml."
        ),
    },
    # ── Prompt with Code Snippet ────────────────────────────────────────
    {
        "instruction": (
            "I have this piece of code and it's running really slowly. It's a "
            "nested loop that checks for duplicate items in a list:\n"
            "```python\n"
            "def find_dupes(lst):\n"
            "    dupes = []\n"
            "    for i in range(len(lst)):\n"
            "        for j in range(i+1, len(lst)):\n"
            "            if lst[i] == lst[j] and lst[i] not in dupes:\n"
            "                dupes.append(lst[i])\n"
            "    return dupes\n"
            "```\n"
            "Can you help me optimize this? It needs to handle lists with "
            "millions of elements. Please keep the function signature the same."
        ),
        "output": (
            "Role: Performance engineer\n"
            "Task: Optimize find_dupes(lst) from O(n²) to O(n).\n"
            "Constraint: Keep signature `find_dupes(lst) -> list`.\n"
            "Scale: millions of elements.\n"
            "Approach hint: Counter or set-based single-pass.\n"
            "Output: Optimized function + brief big-O note."
        ),
    },
    # ── Data Science / ML ───────────────────────────────────────────────
    {
        "instruction": (
            "I want to build a simple binary classification model using "
            "scikit-learn. My dataset is a CSV with about 50,000 rows and "
            "20 features, some numeric and some categorical. The target column "
            "is called 'is_fraud'. I need proper preprocessing including handling "
            "missing values, encoding categorical features, and scaling numeric "
            "ones. Then train a model, evaluate it with precision, recall, F1, "
            "and AUC-ROC, and output a classification report. Could you also add "
            "cross-validation? I'm using Python 3.10. Please write clean, "
            "production-quality code."
        ),
        "output": (
            "Role: ML engineer\n"
            "Task: Binary classification pipeline – target 'is_fraud'.\n"
            "Data: CSV, 50K rows, 20 features (mixed types).\n"
            "Pipeline: impute missing → encode categoricals (OneHot/OrdinalEncoder) "
            "→ scale numerics → classifier (e.g., LogisticRegression/XGBoost).\n"
            "Eval: precision, recall, F1, AUC-ROC, classification_report, 5-fold CV.\n"
            "Requirements: scikit-learn; clean, modular code; Python 3.10."
        ),
    },
    # ── Regex / Text Processing ─────────────────────────────────────────
    {
        "instruction": (
            "Hey, I need a regular expression that can validate email addresses. "
            "But not just a simple one – I need it to handle edge cases like "
            "subdomains, plus signs in the local part, hyphens in domain names, "
            "and it should reject things like double dots or addresses that start "
            "with a dot. Also, can you write a small Python function that uses "
            "this regex and returns True or False? I want it to be RFC 5322 "
            "compliant or at least close to it. Please and thank you!"
        ),
        "output": (
            "Task: Build a near-RFC-5322 email validation regex in Python.\n"
            "Must handle: subdomains, `+` tags, hyphenated domains.\n"
            "Must reject: leading dots, consecutive dots, invalid TLDs.\n"
            "Output: Compiled regex + `validate_email(addr) -> bool` function with test cases."
        ),
    },
    # ── API Design ──────────────────────────────────────────────────────
    {
        "instruction": (
            "So I want to design a RESTful API for a simple blog application. "
            "It should have endpoints for creating, reading, updating, and "
            "deleting blog posts. Each post has a title, body, author, tags, "
            "and timestamps. I also need pagination for listing posts, and "
            "filtering by tag or author. Oh and authentication too, like JWT "
            "tokens. Could you also include proper HTTP status codes and error "
            "responses? I'm using Node.js with Express but I just need the "
            "API design document, not the implementation. Thanks!"
        ),
        "output": (
            "Task: Design RESTful API spec for a blog platform.\n"
            "Resources: Post (title, body, author, tags, created_at, updated_at).\n"
            "Endpoints: CRUD for /posts; list with pagination (?page, ?limit); "
            "filter by ?tag, ?author.\n"
            "Auth: JWT bearer tokens.\n"
            "Include: HTTP status codes, error response schema.\n"
            "Framework context: Express/Node.js.\n"
            "Output: API design doc (no implementation)."
        ),
    },
    # ── Database ────────────────────────────────────────────────────────
    {
        "instruction": (
            "Hi, I need to write a complex SQL query. I have three tables: "
            "orders, customers, and products. I want to find the top 10 "
            "customers by total spend in the last 90 days, but only include "
            "customers who have placed at least 3 orders. For each customer "
            "I need their name, email, total spend, order count, and their "
            "most frequently purchased product. This is for PostgreSQL. I'm "
            "really struggling with the window functions and subqueries "
            "needed for the most frequent product part. Could you help me "
            "write this step by step?"
        ),
        "output": (
            "Role: SQL/PostgreSQL expert\n"
            "Task: Query top 10 customers by spend (last 90 days, min 3 orders).\n"
            "Tables: orders, customers, products.\n"
            "Output columns: name, email, total_spend, order_count, top_product.\n"
            "Techniques: CTE/subquery for aggregation; window function (RANK/ROW_NUMBER) "
            "for most-frequent product.\n"
            "Output: Step-by-step PostgreSQL query with comments."
        ),
    },
    # ── Testing ─────────────────────────────────────────────────────────
    {
        "instruction": (
            "I've written a shopping cart module in Python and I need to add "
            "unit tests for it. The cart has methods for add_item, remove_item, "
            "get_total, apply_discount, and checkout. I want comprehensive "
            "tests using pytest with fixtures, parametrize for edge cases, "
            "and mocking for the payment gateway in checkout. I've never "
            "done mocking before so please explain that part clearly. "
            "Also could you show me how to measure code coverage? I want "
            "at least 90% coverage. Thank you so much!"
        ),
        "output": (
            "Role: QA/test engineer\n"
            "Task: Write pytest suite for shopping cart module.\n"
            "Methods to test: add_item, remove_item, get_total, apply_discount, checkout.\n"
            "Requirements: fixtures for cart setup; @pytest.mark.parametrize for edge cases; "
            "unittest.mock.patch for payment gateway in checkout.\n"
            "Include: coverage setup (pytest-cov, target ≥90%).\n"
            "Output: Complete test file + brief mocking explanation."
        ),
    },
    # ── Security ────────────────────────────────────────────────────────
    {
        "instruction": (
            "I'm building a web application and I'm worried about security. "
            "Can you do a thorough review of my Flask API endpoint that "
            "handles user registration? It takes username, email, and "
            "password from a JSON payload. I want to know about any "
            "potential vulnerabilities like SQL injection, XSS, weak "
            "password storage, and CSRF issues. Then please rewrite the "
            "endpoint with all the security best practices applied. I'm "
            "using SQLAlchemy and I store passwords but I'm not sure if "
            "I'm hashing them correctly."
        ),
        "output": (
            "Role: Security engineer\n"
            "Task: Audit + rewrite Flask user-registration endpoint.\n"
            "Stack: Flask, SQLAlchemy.\n"
            "Check for: SQL injection, XSS, CSRF, weak password hashing, "
            "input validation, rate limiting.\n"
            "Apply: bcrypt/argon2 hashing, parameterized queries, input sanitization, "
            "CSRF tokens, rate limiting.\n"
            "Output: Vulnerability list + secured endpoint code."
        ),
    },
    # ── CLI Tool ────────────────────────────────────────────────────────
    {
        "instruction": (
            "I want to create a command-line tool that watches a directory "
            "for changes and automatically runs a set of commands whenever "
            "a file is modified. Kind of like nodemon but more general "
            "purpose. It should support glob patterns to filter which files "
            "to watch, have a debounce so it doesn't fire too rapidly, and "
            "let me specify the commands in a config file. I want it in "
            "Python using watchdog or similar. Can you build this for me? "
            "It should be installable with pip and have a proper CLI with "
            "argparse or click."
        ),
        "output": (
            "Task: Build a Python CLI file-watcher (like nodemon).\n"
            "Features: glob-based file filtering; debounced change detection; "
            "configurable commands (YAML/JSON config file).\n"
            "Stack: Python, watchdog, click (CLI).\n"
            "Requirements: pip-installable (setup.py/pyproject.toml); "
            "debounce interval configurable.\n"
            "Output: Complete project structure + code."
        ),
    },
    # ── Frontend / CSS ──────────────────────────────────────────────────
    {
        "instruction": (
            "I'm trying to make a responsive navigation bar using just HTML "
            "and CSS, no JavaScript. It should have a logo on the left, "
            "navigation links in the center, and a call-to-action button on "
            "the right. On mobile it should collapse into a hamburger menu. "
            "Wait, can you even do a hamburger menu without JavaScript? If "
            "not, minimal vanilla JS is fine. I want it to look modern and "
            "clean, using flexbox or grid. Dark mode support would be a "
            "nice bonus. Can you write the complete HTML and CSS for this?"
        ),
        "output": (
            "Task: Build responsive navbar (HTML + CSS, minimal JS if needed).\n"
            "Layout: logo (left), nav links (center), CTA button (right).\n"
            "Mobile: hamburger menu (CSS checkbox hack or minimal vanilla JS).\n"
            "Techniques: Flexbox/Grid; media queries.\n"
            "Bonus: CSS custom properties for dark mode toggle.\n"
            "Output: Complete HTML + CSS (+ minimal JS if required)."
        ),
    },
    # ── Async / Concurrency ─────────────────────────────────────────────
    {
        "instruction": (
            "I need to write a Python script that fetches data from about "
            "100 different API endpoints concurrently. Right now I'm doing "
            "it sequentially with requests and it takes forever. I've heard "
            "about asyncio and aiohttp but I've never used them before. "
            "Could you convert my sequential code to async? I also need "
            "proper error handling for timeouts and failed requests, maybe "
            "retry logic, and I want to limit concurrency to 20 at a time "
            "so I don't overwhelm the server. A progress bar would be nice "
            "too. Please show me the full code. Thanks!"
        ),
        "output": (
            "Task: Convert sequential API fetcher to async with concurrency control.\n"
            "Stack: Python asyncio + aiohttp.\n"
            "Requirements: semaphore (max 20 concurrent); retry on timeout/failure "
            "(exponential backoff); progress bar (tqdm/asyncio-compatible).\n"
            "Input: list of ~100 URLs.\n"
            "Output: Full async script with error handling + usage example."
        ),
    },
    # ── System Design ───────────────────────────────────────────────────
    {
        "instruction": (
            "Can you help me design a URL shortener service like bit.ly? "
            "I want to understand the full system architecture. How would "
            "you handle the URL encoding, what database would you use, how "
            "do you handle redirects efficiently, and what about analytics "
            "like click counting and geographic data? Also how would you "
            "scale this to handle millions of requests per day? What about "
            "caching? I have a system design interview coming up and I want "
            "to be prepared to discuss all the trade-offs. Please be very "
            "thorough and cover all the important aspects."
        ),
        "output": (
            "Task: System design – URL shortener (bit.ly-style).\n"
            "Cover:\n"
            "1. URL encoding: base62 hash or counter-based ID.\n"
            "2. Storage: key-value store (Redis) + relational DB (PostgreSQL).\n"
            "3. Redirect flow: 301 vs 302, caching layer.\n"
            "4. Analytics: click count, geo (via IP), async event pipeline.\n"
            "5. Scaling: horizontal, CDN, read replicas, consistent hashing.\n"
            "Format: Architecture diagram description + trade-off discussion."
        ),
    },
    # ── Terraform / IaC ─────────────────────────────────────────────────
    {
        "instruction": (
            "I need to set up a Terraform configuration that creates an AWS "
            "VPC with public and private subnets across two availability "
            "zones, a NAT gateway, an application load balancer, and an "
            "ECS Fargate cluster running a containerized application. I "
            "also want an RDS PostgreSQL instance in the private subnet "
            "with automatic backups. Please use modules where it makes "
            "sense and include variables for things like CIDR blocks and "
            "instance sizes so it's reusable. I'm new to Terraform so "
            "comments would be helpful."
        ),
        "output": (
            "Task: Write Terraform config for AWS infrastructure.\n"
            "Resources: VPC (2 AZs, public + private subnets), NAT gateway, "
            "ALB, ECS Fargate cluster + service, RDS PostgreSQL (private subnet, auto-backup).\n"
            "Design: Modular (VPC module, ECS module, RDS module); "
            "parameterized via variables (CIDR, instance size, etc.).\n"
            "Output: Annotated .tf files, production-ready."
        ),
    },
    # ── Explanation / Teaching ───────────────────────────────────────────
    {
        "instruction": (
            "I've been learning about design patterns and I keep getting "
            "confused between the Factory pattern, Abstract Factory pattern, "
            "and the Builder pattern. They all seem to be about creating "
            "objects but I don't understand when to use which one. Could "
            "you explain each one with a real-world analogy and then show "
            "me Python examples for each? It would be really helpful if "
            "the examples were all related to the same domain, like maybe "
            "building different types of vehicles, so I can see the "
            "differences clearly. Please keep the explanations simple, "
            "I'm an intermediate Python developer."
        ),
        "output": (
            "Role: Software design tutor\n"
            "Task: Compare Factory vs Abstract Factory vs Builder patterns.\n"
            "For each: real-world analogy; when to use; Python example.\n"
            "Unifying domain: Vehicle construction (car, truck, motorcycle).\n"
            "Audience: Intermediate Python developer.\n"
            "Output: Explanations + 3 code examples in same domain."
        ),
    },
    # ── Data Pipeline / ETL ─────────────────────────────────────────────
    {
        "instruction": (
            "I'm working on a data pipeline that needs to extract data from "
            "a REST API, transform it by cleaning up dates, handling nulls, "
            "normalizing string fields, computing some derived columns, and "
            "then load it into a PostgreSQL database. The API returns paginated "
            "JSON. I want the pipeline to be idempotent so I can re-run it "
            "safely, and I need logging for each stage. Should I use Luigi, "
            "Airflow, Prefect, or just plain Python? I'd prefer something "
            "lightweight. Can you write the whole thing? Python 3.10+."
        ),
        "output": (
            "Task: Build lightweight ETL pipeline (API → PostgreSQL).\n"
            "Extract: Paginated REST API (JSON).\n"
            "Transform: Clean dates, handle nulls, normalize strings, derived columns.\n"
            "Load: PostgreSQL (upsert for idempotency).\n"
            "Requirements: Idempotent; per-stage logging; lightweight (plain Python, no Airflow).\n"
            "Python 3.10+.\n"
            "Output: Complete ETL script with logging and upsert logic."
        ),
    },
    # ── Git / Version Control ───────────────────────────────────────────
    {
        "instruction": (
            "So I accidentally committed a large binary file to my git "
            "repository and pushed it. Now the repo is huge and cloning "
            "takes forever. I've already removed the file in a later "
            "commit but it's still in the history. How do I completely "
            "remove this file from the entire git history? I've heard "
            "about git filter-branch and BFG Repo-Cleaner but I'm scared "
            "of messing up the repo. Can you walk me through the safest "
            "approach step by step? Also how do I make sure my teammates "
            "don't have issues after I force push?"
        ),
        "output": (
            "Task: Remove large binary from entire Git history.\n"
            "Options: BFG Repo-Cleaner (recommended) vs git filter-repo.\n"
            "Steps: backup → identify file → purge from history → "
            "force push → team coordination.\n"
            "Include: Safety precautions; teammate re-clone instructions; "
            ".gitignore addition to prevent recurrence.\n"
            "Output: Step-by-step guide with exact commands."
        ),
    },
    # ── Monitoring / Observability ──────────────────────────────────────
    {
        "instruction": (
            "I want to add proper monitoring and alerting to my Python "
            "Django application running in production. I need to track "
            "response times, error rates, database query performance, "
            "and memory usage. I've heard about Prometheus and Grafana "
            "but never set them up. Could you help me set up the whole "
            "stack? I need Django middleware for metrics, a Prometheus "
            "exporter, Grafana dashboards, and alert rules for when "
            "error rate exceeds 5% or response time exceeds 2 seconds. "
            "I'm running everything in Docker containers."
        ),
        "output": (
            "Task: Set up monitoring stack for Django in Docker.\n"
            "Stack: Prometheus + Grafana + django-prometheus.\n"
            "Metrics: response times, error rates, DB query time, memory.\n"
            "Setup:\n"
            "1. Django middleware (django-prometheus).\n"
            "2. Prometheus config (scrape targets).\n"
            "3. Grafana dashboard (4 panels).\n"
            "4. Alerts: error_rate > 5%, p95_latency > 2s.\n"
            "Output: Docker Compose + config files + dashboard JSON."
        ),
    },
    # ── Mobile / React Native ───────────────────────────────────────────
    {
        "instruction": (
            "I'm building a React Native app and I need to implement a "
            "pull-to-refresh FlatList that loads data from an API with "
            "infinite scroll pagination. It should show a loading spinner "
            "at the bottom when fetching more items and display an error "
            "message with a retry button if the network request fails. "
            "I also want to cache the data locally so it's available "
            "offline. Could you write this component using functional "
            "components with hooks? I'm using TypeScript. Make sure to "
            "handle all the loading states properly. Thanks a lot!"
        ),
        "output": (
            "Task: React Native FlatList with pull-to-refresh + infinite scroll.\n"
            "Features: pagination, bottom loading spinner, error/retry UI, "
            "offline cache (AsyncStorage).\n"
            "Stack: React Native, TypeScript, functional components + hooks.\n"
            "Handle: loading/error/empty states.\n"
            "Output: Complete typed component with hook for data fetching."
        ),
    },
    # ── Refactoring ─────────────────────────────────────────────────────
    {
        "instruction": (
            "I have a 500-line Python function that handles user signup, "
            "sends a welcome email, creates a Stripe subscription, logs "
            "the event, and updates the analytics. It's become impossible "
            "to test or maintain. Can you refactor it following SOLID "
            "principles? I want it broken into single-responsibility "
            "classes and functions, with dependency injection so I can "
            "unit test each piece. Keep the external behavior the same "
            "but make the code clean and testable. Use type hints "
            "throughout."
        ),
        "output": (
            "Role: Senior Python developer\n"
            "Task: Refactor monolithic signup function → SOLID architecture.\n"
            "Current: 500-line function (signup + email + Stripe + logging + analytics).\n"
            "Target: Single-responsibility classes; dependency injection; typed interfaces.\n"
            "Constraint: Preserve external behavior.\n"
            "Output: Refactored modules/classes with type hints + example test."
        ),
    },
    # ── Kubernetes ──────────────────────────────────────────────────────
    {
        "instruction": (
            "I need to deploy a microservice to Kubernetes. The service is "
            "a Python FastAPI app in a Docker container. I need a Deployment "
            "with 3 replicas, a Service to expose it internally, an Ingress "
            "with TLS termination, a ConfigMap for app settings, a Secret "
            "for the database password, resource limits, readiness and "
            "liveness probes, and an HPA that scales based on CPU. I'm "
            "fairly new to Kubernetes so please include comments explaining "
            "each resource and how they connect. Also best practices for "
            "a production setup."
        ),
        "output": (
            "Task: Write Kubernetes manifests for FastAPI microservice.\n"
            "Resources: Deployment (3 replicas), Service (ClusterIP), "
            "Ingress (TLS), ConfigMap, Secret, HPA (CPU-based).\n"
            "Include: resource limits/requests; readiness + liveness probes; "
            "comments on each resource; production best practices.\n"
            "Output: Complete annotated YAML manifests."
        ),
    },
    # ── Scripting / Automation ──────────────────────────────────────────
    {
        "instruction": (
            "Every morning I manually check 5 different websites for price "
            "drops on products I'm interested in. It takes about 20 minutes. "
            "Can you write me a Python script that automatically scrapes "
            "these prices, compares them to my target prices, and sends me "
            "an email notification if any price drops below my target? I "
            "want it to run as a cron job. The websites are standard "
            "e-commerce pages with the price in a span tag. I'll provide "
            "the URLs and CSS selectors. Please use BeautifulSoup and "
            "handle cases where the page structure changes."
        ),
        "output": (
            "Task: Build price-monitoring scraper with email alerts.\n"
            "Input: Config file with URLs, CSS selectors, target prices.\n"
            "Stack: Python, BeautifulSoup, requests, smtplib.\n"
            "Logic: Scrape → compare to targets → email if below threshold.\n"
            "Robustness: Handle selector changes gracefully; retry on failures; logging.\n"
            "Deployment: cron-compatible script.\n"
            "Output: Complete script + sample config + cron setup instructions."
        ),
    },
    # ── Performance / Benchmarking ──────────────────────────────────────
    {
        "instruction": (
            "I have a Python function that processes images and it's too "
            "slow for my use case. I need to benchmark it properly first "
            "to find the bottleneck. Then I want to try different "
            "optimization strategies: NumPy vectorization, multiprocessing, "
            "Cython, and maybe even GPU with CuPy. Could you set up a "
            "proper benchmarking framework that tests each approach on "
            "the same input and generates a comparison table with timing "
            "results? I'm processing batches of 1000 RGB images, each "
            "512x512 pixels."
        ),
        "output": (
            "Task: Benchmark + optimize image-processing function.\n"
            "Input: 1000 RGB images, 512×512.\n"
            "Approaches to compare: baseline, NumPy vectorized, multiprocessing, "
            "Cython, CuPy (GPU).\n"
            "Output: Benchmarking framework (timeit/perf_counter) + comparison table; "
            "implementation for each optimization strategy."
        ),
    },
    # ── Short conversational → compressed ───────────────────────────────
    {
        "instruction": (
            "Hey can you help me write a function to reverse a linked list? "
            "I know there's an iterative and recursive way. Just the Python "
            "code please, nothing fancy."
        ),
        "output": (
            "Task: Reverse a singly linked list in Python.\n"
            "Provide: iterative + recursive implementations.\n"
            "Output: Code only, minimal."
        ),
    },
    {
        "instruction": (
            "What's the difference between a process and a thread? I keep "
            "mixing them up. Can you explain it simply with maybe a table "
            "comparing them?"
        ),
        "output": (
            "Task: Explain process vs thread differences.\n"
            "Format: Comparison table + concise summary.\n"
            "Level: Beginner-friendly."
        ),
    },
    # ── Authentication / OAuth ──────────────────────────────────────────
    {
        "instruction": (
            "I'm building a web app and I want users to be able to log in "
            "with their Google account. I've heard of OAuth 2.0 and OpenID "
            "Connect but I find the whole flow really confusing with the "
            "authorization codes and tokens and redirect URIs. Can you "
            "explain the full flow step by step and then write the code "
            "for a FastAPI backend that handles Google OAuth login? I need "
            "it to create a user in my database on first login and return "
            "a JWT session token. Please handle all the error cases too. "
            "I'm really lost here, thank you."
        ),
        "output": (
            "Task: Implement Google OAuth 2.0 login in FastAPI.\n"
            "Flow: Authorization code grant → token exchange → user info → "
            "DB upsert → JWT session.\n"
            "Include: Step-by-step flow explanation; redirect URI setup; "
            "error handling (invalid state, token failure).\n"
            "Output: FastAPI routes + Google OAuth integration code."
        ),
    },
    # ── WebSocket ───────────────────────────────────────────────────────
    {
        "instruction": (
            "I need to build a real-time chat feature for my web app. I "
            "want to use WebSockets so messages appear instantly without "
            "polling. The backend is Python with FastAPI and the frontend "
            "is React. I need multiple chat rooms, typing indicators, "
            "online user lists, and message history loaded from a database "
            "when you join a room. I also want to handle disconnections "
            "gracefully. I've never worked with WebSockets before so "
            "please be thorough. Can you give me both the backend and "
            "frontend code? Thanks so much!"
        ),
        "output": (
            "Task: Build real-time chat with WebSockets.\n"
            "Backend: FastAPI WebSocket endpoint.\n"
            "Frontend: React WebSocket client.\n"
            "Features: Multiple rooms, typing indicators, online users list, "
            "message history from DB on join, reconnection handling.\n"
            "Output: Backend + frontend code with connection management."
        ),
    },
    # ── GraphQL ─────────────────────────────────────────────────────────
    {
        "instruction": (
            "I want to switch my REST API to GraphQL but I'm not sure "
            "where to start. I have a Node.js Express backend with three "
            "resources: users, posts, and comments. Users have many posts, "
            "posts have many comments. I need queries to fetch users with "
            "their posts, posts with comments, and mutations for CRUD "
            "operations. I also want to add authentication middleware and "
            "pagination. Could you set up the full GraphQL server using "
            "Apollo Server? I need the type definitions, resolvers, and "
            "an example of how to call the API from the frontend."
        ),
        "output": (
            "Task: Migrate REST → GraphQL (Apollo Server, Node.js/Express).\n"
            "Schema: User → Posts → Comments (one-to-many relations).\n"
            "Requirements: Queries (nested fetching), CRUD mutations, "
            "auth middleware, cursor-based pagination.\n"
            "Output: Type defs, resolvers, server setup, frontend query examples."
        ),
    },
    # ── Logging / Structured Logs ───────────────────────────────────────
    {
        "instruction": (
            "My application logs are a mess. I'm using print statements "
            "everywhere and when something goes wrong in production I can't "
            "find anything useful. I want to set up proper structured "
            "logging with Python's logging module. I need JSON-formatted "
            "logs with fields like timestamp, level, module, request_id, "
            "and user_id. I also want log rotation, different log levels "
            "for different modules, and integration with my FastAPI app "
            "so each request gets a correlation ID. Can you set all this "
            "up? Also how would I send these logs to something like ELK "
            "or CloudWatch?"
        ),
        "output": (
            "Task: Set up structured JSON logging for Python/FastAPI.\n"
            "Features: JSON format (timestamp, level, module, request_id, user_id); "
            "log rotation; per-module log levels; request correlation ID middleware.\n"
            "Integrations: ELK / CloudWatch shipping guidance.\n"
            "Output: Logging config + FastAPI middleware + shipping setup."
        ),
    },
    # ── Machine Learning Deployment ─────────────────────────────────────
    {
        "instruction": (
            "I've trained a PyTorch image classification model and now I "
            "need to deploy it as an API. I want a FastAPI endpoint that "
            "accepts an image file upload, preprocesses it the same way "
            "I did during training, runs inference, and returns the "
            "predicted class and confidence score. I also need to handle "
            "batching for efficiency, add input validation to reject "
            "non-image files, and serve the model on GPU if available "
            "but fall back to CPU. Health check endpoint too. Can you "
            "write production-quality code with proper error handling? "
            "Also how would I containerize this with Docker?"
        ),
        "output": (
            "Task: Deploy PyTorch image classifier as FastAPI service.\n"
            "Endpoint: POST /predict (image upload) → {class, confidence}.\n"
            "Features: GPU/CPU auto-detect; input validation; batching; "
            "health check endpoint.\n"
            "Containerization: Dockerfile included.\n"
            "Output: Production FastAPI app + Dockerfile."
        ),
    },
    # ── Caching Strategies ──────────────────────────────────────────────
    {
        "instruction": (
            "My Django app is getting slow because it keeps hitting the "
            "database for the same queries over and over. I want to add "
            "caching but I'm not sure about the best strategy. Should I "
            "use Redis or Memcached? I need to cache database query "
            "results, full page responses for anonymous users, and "
            "partial template fragments. I also need cache invalidation "
            "when data changes, and I want to use different TTLs for "
            "different types of data. Could you set all this up with "
            "Django's caching framework and Redis? Show me the settings "
            "configuration and example usage for each caching level."
        ),
        "output": (
            "Task: Implement multi-level caching in Django with Redis.\n"
            "Levels: query result cache, full-page cache (anonymous), "
            "template fragment cache.\n"
            "Requirements: Redis backend; cache invalidation on data change; "
            "per-type TTLs.\n"
            "Output: Django settings + cache decorators + invalidation signals + examples."
        ),
    },
    # ── CI/CD Pipeline ──────────────────────────────────────────────────
    {
        "instruction": (
            "I need to set up a CI/CD pipeline using GitHub Actions for "
            "my Python web application. When someone opens a PR it should "
            "run linting with ruff, type checking with mypy, and the full "
            "test suite with pytest. When code is merged to main it should "
            "build a Docker image, push it to ECR, and deploy to ECS. "
            "I also want Slack notifications on failure. Can you write the "
            "complete workflow files? I have separate staging and production "
            "environments and I want manual approval for production "
            "deployments. Please include caching for pip dependencies to "
            "make it fast."
        ),
        "output": (
            "Task: Write GitHub Actions CI/CD workflows.\n"
            "PR workflow: ruff lint, mypy type check, pytest (with pip cache).\n"
            "Deploy workflow: Docker build → ECR push → ECS deploy.\n"
            "Environments: staging (auto), production (manual approval).\n"
            "Notifications: Slack on failure.\n"
            "Output: Complete .github/workflows YAML files."
        ),
    },
    # ── State Management / Redux ────────────────────────────────────────
    {
        "instruction": (
            "I have a React app and the state management has become a "
            "nightmare. I'm prop drilling everywhere and lifting state up "
            "5 levels. I want to migrate to Redux Toolkit but I'm not "
            "sure how to structure it. I have user authentication state, "
            "a shopping cart, product listings with filters and pagination, "
            "and notification toasts. Can you show me how to set up the "
            "store with slices for each feature, async thunks for API "
            "calls, and how to use selectors and RTK Query for the "
            "product listing? I'm using TypeScript."
        ),
        "output": (
            "Task: Set up Redux Toolkit store for React e-commerce app (TypeScript).\n"
            "Slices: auth, cart, products (with filters/pagination), notifications.\n"
            "Features: createAsyncThunk for API; createSelector for derived state; "
            "RTK Query for product listing.\n"
            "Output: Store config + slice files + typed hooks + usage examples."
        ),
    },
    # ── Networking / DNS ────────────────────────────────────────────────
    {
        "instruction": (
            "I just bought a domain name and I want to understand how to "
            "set up DNS records properly. I need to point the apex domain "
            "and www subdomain to my web server, set up email with Google "
            "Workspace which requires MX records and SPF and DKIM and DMARC "
            "records. I also want to add a subdomain for my staging "
            "environment and another for my API. And what's the deal with "
            "TTL values? How low should they be? This is all really "
            "confusing to me. Can you give me the complete DNS "
            "configuration I need and explain what each record does?"
        ),
        "output": (
            "Task: Complete DNS setup guide for domain.\n"
            "Records needed:\n"
            "- A/AAAA: apex + www → web server.\n"
            "- CNAME: staging, api subdomains.\n"
            "- MX + SPF + DKIM + DMARC: Google Workspace email.\n"
            "- TTL recommendations per record type.\n"
            "Output: Full DNS record table with explanations."
        ),
    },
    # ── Pandas Data Wrangling ───────────────────────────────────────────
    {
        "instruction": (
            "I have two CSV files that I need to merge in Python. One has "
            "customer information with customer_id, name, and email. The "
            "other has order data with order_id, customer_id, product, "
            "amount, and date. I want to merge them on customer_id, then "
            "create a summary DataFrame with each customer's total spend, "
            "number of orders, average order value, first and last order "
            "dates, and their most purchased product. Some customers have "
            "no orders and some orders have missing customer_ids. How do "
            "I handle these? Please use pandas and make it efficient for "
            "large datasets. Show me the full code."
        ),
        "output": (
            "Task: Merge two CSVs + aggregate customer order summary (pandas).\n"
            "Join: customers ← orders on customer_id (left join).\n"
            "Summary: total_spend, order_count, avg_order_value, first/last date, top_product.\n"
            "Edge cases: customers with no orders (NaN fill); orphan orders (report/skip).\n"
            "Output: Efficient pandas script for large datasets."
        ),
    },
    # ── TypeScript Generics ─────────────────────────────────────────────
    {
        "instruction": (
            "I keep writing the same boilerplate code for CRUD operations "
            "in my TypeScript backend. Create user, get user, update user, "
            "delete user. Then the same for products, orders, etc. Can you "
            "help me create a generic base repository class in TypeScript "
            "that handles common CRUD operations for any entity type? I'm "
            "using Prisma as my ORM. I want the generic class to be type "
            "safe so I get autocomplete for entity fields. Also add "
            "pagination, sorting, and filtering support."
        ),
        "output": (
            "Task: Build generic TypeScript CRUD repository over Prisma.\n"
            "Features: Type-safe CRUD (create, read, update, delete); "
            "pagination, sorting, filtering (dynamic where clause).\n"
            "Generics: Parameterized by Prisma model type for full autocomplete.\n"
            "Output: Base repository class + example entity usage."
        ),
    },
    # ── Error Handling Patterns ─────────────────────────────────────────
    {
        "instruction": (
            "My Python application has try/except blocks everywhere and "
            "they all just do 'except Exception: pass' or log the error "
            "and continue. I know this is bad but I'm not sure what "
            "proper error handling looks like. Can you show me the right "
            "patterns? I need custom exceptions for my domain (user not "
            "found, payment failed, validation error), a centralized "
            "error handler for my FastAPI app, proper exception chaining, "
            "and guidance on what to catch vs what to let bubble up. "
            "Real code examples please, not just theory."
        ),
        "output": (
            "Role: Python architect\n"
            "Task: Implement proper error handling patterns.\n"
            "Cover: Custom domain exceptions hierarchy; centralized FastAPI error handler; "
            "exception chaining (from e); catch-vs-propagate guidance.\n"
            "Output: Exception classes + FastAPI middleware + examples of correct patterns."
        ),
    },
    # ── Browser Extension ───────────────────────────────────────────────
    {
        "instruction": (
            "I want to build a Chrome extension that highlights all the "
            "links on any webpage and counts them. It should have a popup "
            "that shows the total link count and lets you filter by "
            "internal vs external links. Clicking a link in the popup "
            "should scroll to it on the page. I've never built a browser "
            "extension before so I need the full manifest.json, the "
            "content script, the popup HTML and JS, and instructions on "
            "how to load and test it. Please use Manifest V3."
        ),
        "output": (
            "Task: Build Chrome extension (Manifest V3) – link counter/highlighter.\n"
            "Features: Highlight all links; popup with count; filter internal/external; "
            "click-to-scroll.\n"
            "Deliverables: manifest.json, content script, popup (HTML + JS).\n"
            "Include: Loading/testing instructions.\n"
            "Output: Complete extension project files."
        ),
    },
    # ── Short: one-liner compression ────────────────────────────────────
    {
        "instruction": (
            "Could you please tell me how to center a div both horizontally "
            "and vertically using CSS? I always forget how to do this and "
            "end up trying random things until something works."
        ),
        "output": (
            "Task: Center a div (horizontal + vertical) with CSS.\n"
            "Show: flexbox method + grid method.\n"
            "Output: Minimal CSS snippets."
        ),
    },
    {
        "instruction": (
            "I'm trying to convert a Python dictionary to a JSON string "
            "but when I use json.dumps it throws an error because some of "
            "the values are datetime objects. How do I handle this? I've been "
            "stuck on this for an hour. Would appreciate any help!"
        ),
        "output": (
            "Task: Serialize Python dict with datetime values to JSON.\n"
            "Solution: Custom json.dumps default handler for datetime.\n"
            "Output: Code snippet with example."
        ),
    },
    {
        "instruction": (
            "Hey quick question – what's the best way to remove duplicate "
            "elements from a list in Python while preserving the original "
            "order? I know about set() but that doesn't keep order. Thanks!"
        ),
        "output": (
            "Task: Deduplicate Python list, preserve order.\n"
            "Output: dict.fromkeys() method + loop-with-set method."
        ),
    },
    # ── Microservices Communication ─────────────────────────────────────
    {
        "instruction": (
            "I'm breaking my monolith into microservices and I'm confused "
            "about how they should communicate. Some people say REST, "
            "others say gRPC, and then there's message queues like RabbitMQ "
            "or Kafka. My services need to share data in near real-time "
            "and I have some operations that need to be synchronous and "
            "others that can be async. Also how do I handle distributed "
            "transactions? The saga pattern keeps coming up but I don't "
            "really understand it. Can you explain all these options with "
            "pros and cons and help me decide what to use for each type "
            "of communication? I'm using Python and Go."
        ),
        "output": (
            "Task: Design inter-service communication for microservices.\n"
            "Compare: REST vs gRPC vs message queues (RabbitMQ/Kafka).\n"
            "Sync: gRPC for low-latency; REST for simplicity.\n"
            "Async: Kafka for event streaming; RabbitMQ for task queues.\n"
            "Distributed transactions: Saga pattern (choreography vs orchestration).\n"
            "Stack: Python + Go.\n"
            "Output: Architecture decision matrix + saga pattern example."
        ),
    },
    # ── Memory Management ───────────────────────────────────────────────
    {
        "instruction": (
            "My Python application is using way too much memory and "
            "eventually gets killed by the OOM killer in production. It "
            "processes large CSV files row by row but memory keeps growing. "
            "I think there might be a memory leak but I'm not sure how to "
            "find it. Can you teach me how to profile memory in Python? "
            "I need to know about tools like memory_profiler, tracemalloc, "
            "and objgraph. Also what are common causes of memory leaks in "
            "Python and how do I fix them? Please include practical "
            "examples I can actually use on my code."
        ),
        "output": (
            "Task: Debug Python memory leak + memory profiling guide.\n"
            "Tools: memory_profiler, tracemalloc, objgraph.\n"
            "Common causes: circular refs, unbounded caches, unclosed files/connections, "
            "global list accumulation.\n"
            "For CSV: use chunked reading (pandas chunksize / csv iterator).\n"
            "Output: Profiling workflow + code examples for each tool."
        ),
    },
    # ── Event-Driven Architecture ───────────────────────────────────────
    {
        "instruction": (
            "I want to implement an event-driven architecture for my "
            "e-commerce platform. When an order is placed, multiple things "
            "need to happen: update inventory, send confirmation email, "
            "notify the warehouse, update analytics, and charge the "
            "payment. Right now these are all in one synchronous function "
            "and if the email service is down the whole order fails. I "
            "want to decouple all of this using events. Should I use "
            "Celery, Redis Pub/Sub, or something else? I'm on Python "
            "with Django. Can you design the event system and write the "
            "code for the publisher and all the consumers?"
        ),
        "output": (
            "Task: Event-driven order processing for Django e-commerce.\n"
            "Events: order.placed → inventory, email, warehouse, analytics, payment.\n"
            "Goal: Decouple so downstream failures don't block ordering.\n"
            "Stack: Django + Celery + Redis (as broker).\n"
            "Output: Event publisher, consumer tasks, Celery config, retry policy."
        ),
    },
    # ── PDF Generation ──────────────────────────────────────────────────
    {
        "instruction": (
            "I need to generate PDF invoices from my Python web application. "
            "Each invoice should have a company logo, customer details, a "
            "table of line items with quantities and prices, subtotal, tax, "
            "and total. The table needs to handle page breaks if there are "
            "many items. I also want to add a footer with payment terms "
            "and a QR code linking to an online payment page. What library "
            "should I use – ReportLab, WeasyPrint, or something else? "
            "Can you write the complete code? It needs to look professional."
        ),
        "output": (
            "Task: Generate PDF invoices in Python.\n"
            "Content: Logo, customer info, line-item table (with page breaks), "
            "subtotal/tax/total, footer (payment terms + QR code).\n"
            "Library: ReportLab (recommended) or WeasyPrint.\n"
            "Output: Complete invoice generator function + template."
        ),
    },
    # ── Rate Limiting ───────────────────────────────────────────────────
    {
        "instruction": (
            "My API keeps getting hammered by some users making too many "
            "requests. I want to add rate limiting but I want to do it "
            "properly. I need different limits for different endpoints – "
            "like 100 requests per minute for general endpoints but only "
            "10 per minute for expensive operations like report generation. "
            "I also want per-user limits, not just global. I'm using "
            "FastAPI with Redis. Should I use a token bucket or sliding "
            "window algorithm? Can you implement it as middleware? Also "
            "I need proper 429 responses with Retry-After headers."
        ),
        "output": (
            "Task: Implement per-user, per-endpoint rate limiting in FastAPI.\n"
            "Algorithm: Sliding window (Redis sorted sets).\n"
            "Limits: Configurable per endpoint (e.g., 100/min general, 10/min heavy).\n"
            "Requirements: Redis backend; 429 response with Retry-After header.\n"
            "Output: FastAPI middleware + Redis rate limiter + decorator."
        ),
    },
    # ── Elasticsearch ───────────────────────────────────────────────────
    {
        "instruction": (
            "I have a product catalog with about 500,000 items and my SQL "
            "LIKE queries are way too slow for the search feature. I want "
            "to switch to Elasticsearch for full-text search. I need to "
            "index product names, descriptions, categories, and tags. The "
            "search should support typo tolerance, synonym matching, "
            "faceted filtering by category and price range, and sorting "
            "by relevance or price. Can you help me set up the ES index "
            "with proper mappings, write the indexing pipeline, and build "
            "the search query? I'm using Python. Also how do I keep ES "
            "in sync with my PostgreSQL database?"
        ),
        "output": (
            "Task: Set up Elasticsearch for product catalog search.\n"
            "Index: product (name, description, categories, tags).\n"
            "Features: Full-text with typo tolerance (fuzziness), synonyms, "
            "faceted filters (category, price range), relevance + price sorting.\n"
            "Sync: PG → ES via change-data-capture or periodic reindex.\n"
            "Stack: Python (elasticsearch-py).\n"
            "Output: Index mapping, indexing script, search query builder."
        ),
    },
    # ── SSH / Server Hardening ──────────────────────────────────────────
    {
        "instruction": (
            "I just set up a new Ubuntu server on DigitalOcean and I want "
            "to make it secure before deploying anything. I know I should "
            "disable root SSH login and use key-based auth but what else? "
            "I need a complete security checklist and the actual commands "
            "to run. Things like firewall setup, fail2ban, automatic "
            "security updates, disabling unnecessary services, and maybe "
            "setting up a non-root user. Oh and I also need to configure "
            "SSH properly. Please give me a step by step guide I can "
            "follow. I'm not a sysadmin so be explicit."
        ),
        "output": (
            "Task: Ubuntu server hardening checklist.\n"
            "Steps:\n"
            "1. Create non-root user + sudo.\n"
            "2. SSH: key-only auth, disable root, change port.\n"
            "3. UFW firewall (allow only 22, 80, 443).\n"
            "4. fail2ban config.\n"
            "5. unattended-upgrades for security patches.\n"
            "6. Disable unused services.\n"
            "Output: Step-by-step commands for each item."
        ),
    },
    # ── Python decorators deep-dive ─────────────────────────────────────
    {
        "instruction": (
            "I've been using decorators in Python for a while but I don't "
            "really understand how they work under the hood. I can use "
            "@staticmethod and @property but when it comes to writing my "
            "own decorators I get lost, especially ones that take arguments "
            "or work on class methods. Can you explain decorators from "
            "first principles? Start with simple ones, then decorators "
            "with arguments, class-based decorators, and stacking multiple "
            "decorators. Real world examples please like timing, caching, "
            "authentication checks, and retry logic."
        ),
        "output": (
            "Role: Python instructor\n"
            "Task: Deep-dive on Python decorators.\n"
            "Progression: Simple → with arguments → class-based → stacking.\n"
            "Examples: timing, caching (memoize), auth check, retry with backoff.\n"
            "Include: How functools.wraps works; decorator on class methods.\n"
            "Output: Tutorial with runnable code examples."
        ),
    },
    # ── Makefile / Build system ─────────────────────────────────────────
    {
        "instruction": (
            "I want to create a Makefile for my Python project that has "
            "common development commands. I need targets for setting up "
            "the virtual environment, installing dependencies, running "
            "tests with pytest, linting with ruff, formatting with black, "
            "type checking with mypy, building a Docker image, and a clean "
            "target. Some targets should depend on others, like test should "
            "require lint to pass first. I've never written a Makefile "
            "before so please explain the syntax. Also make sure it works "
            "on both Linux and macOS."
        ),
        "output": (
            "Task: Write a Makefile for Python project development.\n"
            "Targets: venv, install, test, lint (ruff), format (black), "
            "typecheck (mypy), docker-build, clean.\n"
            "Dependencies: test depends on lint.\n"
            "Requirements: Cross-platform (Linux + macOS); commented syntax.\n"
            "Output: Complete Makefile with explanations."
        ),
    },
    # ── Web Scraping ────────────────────────────────────────────────────
    {
        "instruction": (
            "I need to scrape product data from an e-commerce website. The "
            "problem is the page loads products dynamically with JavaScript "
            "so requests + BeautifulSoup just gives me an empty page. I've "
            "heard about Selenium and Playwright. Which one should I use? "
            "I need to scroll down to load more products (infinite scroll), "
            "then extract the name, price, rating, and image URL for each "
            "product. I also need to handle anti-bot detection and add "
            "random delays. Can you write the scraper? I want to save "
            "the data to a CSV file. Using Python."
        ),
        "output": (
            "Task: Scrape dynamic JS-rendered e-commerce page.\n"
            "Tool: Playwright (recommended over Selenium for modern sites).\n"
            "Features: Infinite scroll handling, data extraction (name, price, "
            "rating, image URL), anti-bot evasion (random delays, user-agent rotation).\n"
            "Output: CSV. Stack: Python + Playwright.\n"
            "Output: Complete scraper script → CSV."
        ),
    },
    # ── Database Migration ──────────────────────────────────────────────
    {
        "instruction": (
            "I'm using Alembic with SQLAlchemy for database migrations "
            "but I keep running into problems. Sometimes the migration "
            "history gets out of sync, or I make a mistake in a migration "
            "and need to roll back. I also need to add a new column to "
            "an existing table that has millions of rows without locking "
            "the table or causing downtime. And how do I handle data "
            "migrations where I need to transform existing data? Can you "
            "give me a comprehensive guide to Alembic best practices "
            "and write the migrations I need?"
        ),
        "output": (
            "Task: Alembic/SQLAlchemy migration best practices guide.\n"
            "Cover: Sync issues (stamp/heads), rollback strategies, "
            "zero-downtime column addition (nullable + backfill + constraint), "
            "data migrations (run_migrations_online with batch ops).\n"
            "Output: Best practices doc + example migration scripts."
        ),
    },
    # ── Concurrency / Threading ─────────────────────────────────────────
    {
        "instruction": (
            "I need to process thousands of files in a directory and for "
            "each file I need to read it, parse some data, make an API "
            "call with that data, and write the result to an output file. "
            "Doing this sequentially takes hours. I want to parallelize "
            "it but I'm confused about whether to use threading, "
            "multiprocessing, or concurrent.futures in Python. The API "
            "call is the bottleneck (I/O bound). How many threads should "
            "I use? How do I handle errors without crashing the whole "
            "batch? I need a progress bar too. Can you write the code?"
        ),
        "output": (
            "Task: Parallelize file processing pipeline (I/O-bound).\n"
            "Steps per file: read → parse → API call → write result.\n"
            "Approach: concurrent.futures.ThreadPoolExecutor (I/O-bound = threads).\n"
            "Handle: Error isolation (per-file try/except), progress bar (tqdm), "
            "configurable thread count.\n"
            "Output: Complete parallel processor script."
        ),
    },
    # ── Docker Multi-Stage ──────────────────────────────────────────────
    {
        "instruction": (
            "My Docker image for my Python FastAPI app is 1.2 GB and it "
            "takes forever to build and push. I know there are ways to "
            "make it smaller. I've heard about multi-stage builds and "
            "using slim or alpine base images. My app needs numpy, "
            "pandas, scikit-learn which have C extensions so alpine "
            "might be tricky. Can you rewrite my Dockerfile using "
            "multi-stage builds to minimize the final image size? Also "
            "add proper .dockerignore, layer caching for pip install, "
            "and run as non-root user for security."
        ),
        "output": (
            "Task: Optimize Dockerfile for Python FastAPI app.\n"
            "Approach: Multi-stage build (builder + runtime).\n"
            "Base: python:3.11-slim (not alpine, due to C extensions).\n"
            "Optimizations: Layer caching for pip; .dockerignore; non-root user; "
            "minimal final stage (no build tools).\n"
            "Dependencies: numpy, pandas, scikit-learn.\n"
            "Output: Dockerfile + .dockerignore."
        ),
    },
    # ── Configuration Management ────────────────────────────────────────
    {
        "instruction": (
            "My Python app has configuration scattered everywhere – some "
            "in environment variables, some in a .env file, some hardcoded "
            "in the code, and some in a YAML file. It's a mess and I keep "
            "having different configs cause bugs in production vs "
            "development. Can you help me set up a proper configuration "
            "management system using Pydantic Settings? I need validation, "
            "type coercion, nested configs, secrets from env vars, default "
            "values, and different configs for dev/staging/prod. Also "
            "document all the config options automatically."
        ),
        "output": (
            "Task: Centralized Python config management with Pydantic Settings.\n"
            "Features: Env-var loading, .env file support, type validation, "
            "nested configs, per-environment overrides (dev/staging/prod), "
            "secrets handling.\n"
            "Include: Auto-generated config documentation.\n"
            "Output: Pydantic Settings classes + usage examples + env templates."
        ),
    },
    # ── Data Visualization ──────────────────────────────────────────────
    {
        "instruction": (
            "I have a dataset of city temperatures over 30 years and I "
            "want to create a beautiful interactive dashboard. I need a "
            "time series line chart showing temperature trends, a heatmap "
            "of temperatures by month and year, a box plot comparing "
            "seasonal distributions, and a geographic map colored by "
            "average temperature. I'd prefer using Plotly for interactivity. "
            "Can you write the Python code? The data is in a CSV with "
            "columns: city, date, temperature, latitude, longitude. "
            "Make it a Dash app so I can add dropdown filters for city."
        ),
        "output": (
            "Task: Interactive temperature dashboard (Plotly Dash).\n"
            "Charts: Time series line, monthly heatmap, seasonal box plot, "
            "geographic scatter map.\n"
            "Data: CSV (city, date, temperature, lat, lon).\n"
            "Features: City dropdown filter; interactive tooltips.\n"
            "Stack: Python, Plotly, Dash.\n"
            "Output: Complete Dash app code."
        ),
    },
    # ── Short compressions (variety) ────────────────────────────────────
    {
        "instruction": (
            "Can you explain what the yield keyword does in Python? I keep "
            "seeing it in code but when I try to use it myself nothing "
            "seems to work. I think it's related to generators but how "
            "is a generator different from a regular function? Please help."
        ),
        "output": (
            "Task: Explain Python yield keyword + generators.\n"
            "Cover: Generator vs function; lazy evaluation; send/throw; use cases.\n"
            "Output: Explanation + examples."
        ),
    },
    {
        "instruction": (
            "How do I set up pre-commit hooks in a Git repository? I want "
            "to automatically run linting and formatting before every "
            "commit. I'm using Python with ruff and black. Just need the "
            "setup steps and the config file. Thanks."
        ),
        "output": (
            "Task: Set up Git pre-commit hooks (ruff + black).\n"
            "Tool: pre-commit framework.\n"
            "Output: .pre-commit-config.yaml + install steps."
        ),
    },
    {
        "instruction": (
            "What are Python context managers and how do I write my own? "
            "I understand the with statement for files but that's about "
            "it. When would I want to create a custom one? Also what's "
            "the difference between using a class with __enter__/__exit__ "
            "versus the contextlib decorator approach?"
        ),
        "output": (
            "Task: Explain Python context managers.\n"
            "Cover: Class-based (__enter__/__exit__) vs @contextmanager.\n"
            "Use cases: Resource cleanup, DB transactions, temp state changes.\n"
            "Output: Examples of both approaches."
        ),
    },
    {
        "instruction": (
            "I need to parse command-line arguments in my Python script. "
            "I've used sys.argv and argparse before but heard that click "
            "and typer are better. What do you recommend for a CLI that "
            "has subcommands like git (e.g., my-tool init, my-tool run, "
            "my-tool config)? Just need a working skeleton."
        ),
        "output": (
            "Task: Python CLI with subcommands.\n"
            "Compare: argparse vs click vs typer.\n"
            "Recommendation: typer for modern apps.\n"
            "Output: Working skeleton with init/run/config subcommands."
        ),
    },
    # ╔═══════════════════════════════════════════════════════════════════╗
    # ║  SHORT-PROMPT COMPRESSION (40-70 token inputs, ≥40% reduction)  ║
    # ║  Teaches the model to compress even brief prompts aggressively. ║
    # ╚═══════════════════════════════════════════════════════════════════╝
    {
        "instruction": (
            "Can you please help me write a function in Python that takes a list "
            "of numbers and returns the second largest number? I'd appreciate it "
            "if you could handle edge cases too. Thank you!"
        ),
        "output": (
            "Task: Python fn → second largest from list.\n"
            "Handle: duplicates, len<2.\n"
            "Output: Function."
        ),
    },
    {
        "instruction": (
            "Hey, could you explain how CSS flexbox works? I keep getting confused "
            "about justify-content and align-items. A simple example would help. Thanks!"
        ),
        "output": (
            "Task: Explain CSS flexbox.\n"
            "Focus: justify-content vs align-items.\n"
            "Output: Explanation + example."
        ),
    },
    {
        "instruction": (
            "I need a bash script that finds all files larger than 100MB in a "
            "directory and lists them sorted by size. Could you write that for me? "
            "Thanks so much!"
        ),
        "output": (
            "Task: Bash → find files >100MB, sort by size.\n"
            "Output: Script."
        ),
    },
    {
        "instruction": (
            "Could you help me write a SQL query that joins two tables, orders "
            "and customers, on customer_id and returns the top 5 customers by "
            "total spend? I'd really appreciate it!"
        ),
        "output": (
            "Task: SQL JOIN orders+customers → top 5 by total spend.\n"
            "Output: Query."
        ),
    },
    {
        "instruction": (
            "Hi! I'm trying to set up a virtual environment in Python but I keep "
            "getting errors. Can you walk me through the steps? I'm on Windows. "
            "Thank you!"
        ),
        "output": (
            "Task: Python venv setup on Windows.\n"
            "Output: Step-by-step commands."
        ),
    },
    {
        "instruction": (
            "Can you please write a simple REST API in Flask with one GET endpoint "
            "that returns a JSON list of users from a dictionary? I'm new to Flask "
            "so please keep it simple. Thanks!"
        ),
        "output": (
            "Task: Flask GET /users → JSON from dict.\n"
            "Output: Minimal working app."
        ),
    },
    {
        "instruction": (
            "Hey I need help writing a regex pattern that matches email addresses. "
            "It should work for common formats. Can you explain the pattern too? Thanks!"
        ),
        "output": (
            "Task: Regex for email validation + explanation.\n"
            "Output: Pattern + breakdown."
        ),
    },
    {
        "instruction": (
            "I want to sort a Python dictionary by its values in descending order. "
            "I've tried a few things but nothing works. Could you please show me "
            "the correct way? Thank you so much!"
        ),
        "output": (
            "Task: Sort Python dict by values (descending).\n"
            "Output: Code snippet."
        ),
    },
    {
        "instruction": (
            "Can you help me write a simple Dockerfile for a Node.js Express app? "
            "I just need it to install dependencies and start the server. "
            "Thank you!"
        ),
        "output": (
            "Task: Dockerfile for Node.js Express.\n"
            "Steps: Install deps → start server.\n"
            "Output: Dockerfile."
        ),
    },
    {
        "instruction": (
            "I'm trying to understand the difference between let, const, and var "
            "in JavaScript. Could you explain when to use each one with examples? "
            "I keep getting confused. Thanks!"
        ),
        "output": (
            "Task: Explain let vs const vs var.\n"
            "Include: Scope, hoisting, reassignment rules.\n"
            "Output: Comparison + examples."
        ),
    },
    # ╔═══════════════════════════════════════════════════════════════════╗
    # ║  HIGH COMPRESSION RATIO EXAMPLES (target ≥50% reduction)        ║
    # ║  These teach the model to be ruthlessly concise.                 ║
    # ╚═══════════════════════════════════════════════════════════════════╝
    {
        "instruction": (
            "Hey there, I've been working on this project for a while now and "
            "I really need some help. I'm trying to build a web scraper in Python "
            "that can go to a website, find all the product listings on the page, "
            "grab the product name, the price, and whether it's in stock or not, "
            "and then save everything into a CSV file. I've tried using requests "
            "and BeautifulSoup before but I always run into issues with the HTML "
            "parsing. The website I'm scraping uses standard HTML with div elements "
            "for each product card. Could you write a clean Python script that does "
            "this? I'd like it to be well-organized and handle errors gracefully. "
            "Oh and if possible, add a small delay between requests so I don't get "
            "blocked. Thank you so much for your help, I really appreciate it!"
        ),
        "output": (
            "Task: Python scraper → extract product name/price/stock → CSV.\n"
            "Stack: requests + BeautifulSoup.\n"
            "Include: Rate limiting, error handling.\n"
            "Output: Clean script."
        ),
    },
    {
        "instruction": (
            "I'm a computer science student and I have an exam coming up next week "
            "on data structures. I really need to understand hash tables better. "
            "Like, how do they actually work internally? What happens when there's "
            "a collision? I know there are different ways to handle collisions like "
            "chaining and open addressing but I don't really understand the "
            "differences. Could you explain the whole thing from scratch and then "
            "implement a hash table in Python with both collision handling "
            "strategies? I'd like the implementation to support insert, get, delete, "
            "and resizing when the load factor gets too high. Please include "
            "comments explaining each part. I want to actually understand it, not "
            "just copy paste code. Thanks for being patient with me!"
        ),
        "output": (
            "Task: Implement Python hash table with chaining + open addressing.\n"
            "Methods: insert, get, delete, auto-resize.\n"
            "Include: Collision handling explanation; commented code.\n"
            "Output: Two implementations + complexity analysis."
        ),
    },
    {
        "instruction": (
            "Hello! I'm working on a personal finance application and I need to "
            "create a REST API endpoint that handles user transactions. The "
            "endpoint should accept POST requests with a JSON body containing the "
            "transaction amount, category (like groceries, rent, entertainment, "
            "etc.), date, and an optional description. It needs to validate the "
            "input – make sure the amount is positive, the category is from a "
            "predefined list, and the date is not in the future. Then it should "
            "save the transaction to a PostgreSQL database and return the created "
            "transaction with a unique ID and timestamp. I'm using FastAPI with "
            "SQLAlchemy. Could you also set up the database model and Pydantic "
            "schemas? I'd love proper error messages too. Oh and please add "
            "authentication with JWT so only logged-in users can add transactions. "
            "Sorry for the long message but I wanted to be thorough. Thanks!"
        ),
        "output": (
            "Task: FastAPI POST /transactions endpoint.\n"
            "Input: amount (+), category (enum), date (≤today), description (opt).\n"
            "Stack: FastAPI + SQLAlchemy + PostgreSQL.\n"
            "Include: DB model, Pydantic schemas, JWT auth, validation errors.\n"
            "Output: Endpoint + model + schema code."
        ),
    },
    {
        "instruction": (
            "So I have this really annoying problem at work. We use AWS and we have "
            "a bunch of Lambda functions that process files uploaded to S3. The "
            "problem is that sometimes the Lambda function gets triggered multiple "
            "times for the same file because S3 can send duplicate events. This "
            "causes our data pipeline to process the same file twice, which messes "
            "up our analytics. I've been reading about idempotency and I think we "
            "need to implement some kind of deduplication mechanism. Maybe we could "
            "use DynamoDB to track which files have been processed? Or maybe there's "
            "a better approach? The Lambda function is written in Python. I need a "
            "robust solution that handles edge cases like the Lambda timing out "
            "mid-processing. I've been losing sleep over this. Any help would be "
            "amazing, thanks!"
        ),
        "output": (
            "Task: Add idempotency to AWS Lambda (S3-triggered).\n"
            "Problem: Duplicate S3 events → double processing.\n"
            "Solution: DynamoDB dedup table (event ID + TTL) with conditional put.\n"
            "Handle: Timeout mid-processing (lease pattern).\n"
            "Output: Python Lambda with idempotency guard."
        ),
    },
    {
        "instruction": (
            "Hi everyone! I'm building a portfolio website and I want to have a "
            "nice animated landing page. When the user first loads the page, I want "
            "my name to fade in from the top, then a subtitle to slide in from the "
            "left, then three skill badges to pop up one by one with a slight "
            "delay between each, and finally a 'View My Work' button to fade in at "
            "the bottom. I want all of this to look smooth and professional. I've "
            "tried using CSS animations before but I can never get the timing and "
            "sequencing right. Should I use CSS animations, GSAP, or Framer Motion? "
            "I'm open to any approach but I'd prefer something lightweight. My "
            "site is built with plain HTML and CSS, no React. Can you write the "
            "complete HTML and CSS with the animations? Make it responsive too. "
            "Thank you!"
        ),
        "output": (
            "Task: Animated landing page (pure HTML/CSS).\n"
            "Sequence: Name fade-in → subtitle slide-left → 3 badges pop (staggered) → CTA fade-in.\n"
            "Approach: CSS @keyframes + animation-delay.\n"
            "Requirements: Responsive, lightweight.\n"
            "Output: HTML + CSS."
        ),
    },
    {
        "instruction": (
            "I'm trying to understand how to use Python's asyncio library properly. "
            "I've read the docs but they're so confusing. Like what's the difference "
            "between a coroutine and a task? When do I use asyncio.gather versus "
            "asyncio.wait? What about asyncio.create_task versus just awaiting a "
            "coroutine directly? And how does the event loop actually work under "
            "the hood? I keep getting errors like 'coroutine was never awaited' "
            "and 'this event loop is already running'. It would be really helpful "
            "if you could create a comprehensive tutorial with progressive examples, "
            "starting from the absolute basics and building up to real-world "
            "patterns like running multiple API calls concurrently. Please include "
            "common pitfalls and how to avoid them."
        ),
        "output": (
            "Task: Python asyncio tutorial (basics → advanced).\n"
            "Cover: coroutine vs task; gather vs wait; create_task vs await; event loop internals.\n"
            "Common errors: 'never awaited', 'loop already running'.\n"
            "Progression: Basic → concurrent API calls.\n"
            "Output: Progressive examples + pitfall guide."
        ),
    },
    {
        "instruction": (
            "Hey! So I need to set up a complete development environment for a new "
            "project at my company. We're going to be building a SaaS application "
            "with a React frontend, a Python FastAPI backend, PostgreSQL for the "
            "main database, Redis for caching and session storage, and Celery for "
            "background job processing. I need a Docker Compose setup that runs "
            "all of these services together with hot reloading for both the "
            "frontend and backend during development. I also need environment "
            "variables properly configured, health checks for all services, "
            "persistent volumes for the databases, and a shared network. Oh and "
            "we'll need a Nginx reverse proxy in front to route /api requests to "
            "the backend and everything else to the frontend. Could you write the "
            "complete docker-compose.yml and all the necessary Dockerfiles? We "
            "have about 8 developers on the team so it needs to be well "
            "documented. Thank you!!"
        ),
        "output": (
            "Task: Docker Compose dev environment for SaaS.\n"
            "Services: React (hot-reload) + FastAPI (hot-reload) + PostgreSQL + Redis + Celery + Nginx (reverse proxy).\n"
            "Requirements: Env vars, health checks, persistent volumes, shared network, /api routing.\n"
            "Output: docker-compose.yml + Dockerfiles + comments."
        ),
    },
    {
        "instruction": (
            "I've been tasked with implementing a full-text search feature for our "
            "internal knowledge base application. We have about 50,000 documents "
            "stored in PostgreSQL. The search needs to handle typos, synonyms, "
            "phrase matching, and should rank results by relevance. We also need "
            "filters for document type, author, date range, and tags. I've been "
            "going back and forth between using PostgreSQL's built-in full-text "
            "search capabilities (tsvector, tsquery) versus setting up a separate "
            "Elasticsearch instance. On one hand, keeping everything in Postgres "
            "is simpler, but on the other hand, Elasticsearch has more powerful "
            "search features. What would you recommend for our use case? And "
            "could you implement whatever you recommend? We're using Python with "
            "Django. The search results should include highlighted snippets showing "
            "where the match occurred. Please make it production-ready."
        ),
        "output": (
            "Task: Full-text search for 50K-doc knowledge base.\n"
            "Recommendation: PostgreSQL tsvector/tsquery (simpler, sufficient at this scale).\n"
            "Features: Typo tolerance (trigram), synonyms (thesaurus), phrase match, relevance ranking.\n"
            "Filters: doc_type, author, date_range, tags.\n"
            "Stack: Django + PostgreSQL.\n"
            "Output: Search implementation with highlighted snippets."
        ),
    },
    {
        "instruction": (
            "OK so this is a bit embarrassing but I need help with Git. I know "
            "the basics like commit, push, pull, and branching. But my team just "
            "started using a proper Git workflow and now I need to understand "
            "rebasing, cherry-picking, interactive rebase, squashing commits, "
            "resolving merge conflicts properly, using git stash, and bisect for "
            "finding bugs. I also keep hearing about 'conventional commits' and "
            "I'm not sure what that means. Could you create a comprehensive "
            "practical guide that covers all of these with real examples? I learn "
            "best from seeing actual command sequences. Not just 'git rebase' "
            "but show me a realistic scenario where I'd use it and walk through "
            "every step. Please don't judge me for not knowing this stuff already, "
            "I'm trying to learn! Thanks!"
        ),
        "output": (
            "Task: Advanced Git practical guide.\n"
            "Topics: rebase, cherry-pick, interactive rebase, squash, conflict resolution, stash, bisect, conventional commits.\n"
            "Format: Realistic scenario per topic + command sequence.\n"
            "Output: Step-by-step guide with examples."
        ),
    },
    {
        "instruction": (
            "I need to build a notification system for our application. Users "
            "should be able to receive notifications through multiple channels: "
            "in-app notifications (stored in database), email notifications, "
            "and push notifications to their mobile devices. Each notification "
            "type should be configurable per user – they should be able to turn "
            "off email notifications but keep in-app ones, for example. We also "
            "need notification batching so users don't get spammed – like if "
            "there are 10 new comments on their post, send one summary email "
            "instead of 10 separate ones. The backend is Django with Celery. "
            "I need the data model, the notification service class, the Celery "
            "tasks for async delivery, and the API endpoints for marking "
            "notifications as read. This is a big feature but I need it "
            "implemented properly from the start. Thank you."
        ),
        "output": (
            "Task: Multi-channel notification system (Django + Celery).\n"
            "Channels: In-app (DB), email, mobile push.\n"
            "Features: Per-user channel preferences, notification batching/digest, mark-as-read API.\n"
            "Deliverables: Data model, service class, Celery tasks, API endpoints.\n"
            "Output: Complete implementation."
        ),
    },
    {
        "instruction": (
            "So I work at a small startup and we just got our first few paying "
            "customers. Our application handles payments through Stripe. Now my "
            "boss wants me to implement a subscription management system. We have "
            "three pricing tiers: Basic ($9/month), Pro ($29/month), and Enterprise "
            "($99/month). Each tier has different feature limits. I need to handle "
            "subscription creation, upgrades, downgrades, cancellations, failed "
            "payments, and webhook handling for Stripe events. I also need to "
            "enforce feature limits based on the subscription tier – for example, "
            "Basic users can only create 5 projects while Pro users get 25. The "
            "backend is FastAPI with SQLAlchemy. I've integrated Stripe before "
            "for one-time payments but subscriptions are new to me. Could you "
            "build this end to end? I need the database models, the Stripe "
            "integration code, the webhook handler, and the API endpoints. "
            "Please make it production-ready because we have real customers now. "
            "I really appreciate your help!"
        ),
        "output": (
            "Task: Stripe subscription system (FastAPI + SQLAlchemy).\n"
            "Tiers: Basic ($9), Pro ($29), Enterprise ($99) with feature limits.\n"
            "Features: Create/upgrade/downgrade/cancel subscriptions; failed payment handling; Stripe webhook processing; feature-limit enforcement.\n"
            "Output: DB models + Stripe integration + webhook handler + API endpoints."
        ),
    },
    {
        "instruction": (
            "Hey, I need help writing a comprehensive README.md for my open source "
            "Python library. The library is called 'dataclean' and it provides "
            "utilities for cleaning and preprocessing tabular data. It has functions "
            "for handling missing values, detecting and removing outliers, "
            "normalizing column names, type inference, deduplication, and a "
            "pipeline class that chains multiple cleaning steps together. I want "
            "the README to have a project description, feature list, installation "
            "instructions (pip and from source), a quick start guide with code "
            "examples, detailed API documentation for the main classes and "
            "functions, a section showing the pipeline usage, contributing "
            "guidelines, license information, and badges for PyPI version, build "
            "status, and code coverage. I want it to look professional like the "
            "READMEs you see on popular repos. Thanks!"
        ),
        "output": (
            "Task: Write README.md for 'dataclean' Python library.\n"
            "Sections: Description, features, install (pip + source), quickstart, API docs, pipeline usage, contributing, license.\n"
            "Badges: PyPI, build status, coverage.\n"
            "Output: Complete professional README."
        ),
    },
    {
        "instruction": (
            "I'm preparing for a technical interview at a FAANG company and I "
            "really need to practice medium-hard LeetCode problems. Can you give "
            "me a problem about graphs, specifically finding the shortest path in "
            "a weighted graph with some twist or constraint that makes it more "
            "interesting than basic Dijkstra? Then walk me through how to think "
            "about it – like the brute force approach first, then optimize it. "
            "I want to see the thought process, not just the final solution. "
            "Write the code in Python with proper comments and analyze the time "
            "and space complexity. Also give me two follow-up variations that "
            "could be asked by the interviewer. This would really help me with "
            "my preparation. I have the interview in two weeks and I'm quite "
            "nervous about it. Thanks for your help!"
        ),
        "output": (
            "Task: Graph interview problem (weighted shortest path with constraint).\n"
            "Format: Problem → brute force → optimized solution → Python code (commented) → complexity analysis → 2 follow-ups.\n"
            "Output: Complete interview prep walkthrough."
        ),
    },
    {
        "instruction": (
            "We need to implement role-based access control (RBAC) for our "
            "application. We have four roles: admin, manager, editor, and viewer. "
            "Admins can do everything. Managers can create and manage users in "
            "their team, edit and publish content, and view reports. Editors can "
            "create and edit content but not publish it. Viewers can only read "
            "content. We also need resource-level permissions – for example, an "
            "editor should only be able to edit content they created, unless a "
            "manager grants them access to other content. The backend is FastAPI "
            "with SQLAlchemy. I need the database schema for roles, permissions, "
            "and user-role assignments, middleware or decorators for checking "
            "permissions on endpoints, and an admin API for managing roles. "
            "Please follow the principle of least privilege and make it extensible "
            "so we can add new roles and permissions easily. This is security-"
            "critical so it needs to be done right."
        ),
        "output": (
            "Task: RBAC system for FastAPI + SQLAlchemy.\n"
            "Roles: admin, manager, editor, viewer.\n"
            "Features: Role hierarchy; resource-level permissions (creator-based); role/permission management API.\n"
            "Principle: Least privilege, extensible design.\n"
            "Output: DB schema + permission decorators + admin API."
        ),
    },
    # ── Math Word Problems ──────────────────────────────────────────────
    {
        "instruction": (
            "Hey I really need help with this math problem. So there's a train "
            "that leaves Station A heading east at 60 miles per hour. At the same "
            "time, another train leaves Station B heading west at 80 miles per "
            "hour. The two stations are 280 miles apart. I need to figure out "
            "when the two trains will meet and how far from Station A the meeting "
            "point will be. Could you please show me all the steps and explain "
            "the reasoning? I keep getting confused with these distance rate time "
            "problems. Thanks so much!"
        ),
        "output": (
            "Task: Solve relative-motion problem.\n"
            "Given: Train A → east @ 60 mph from Station A; Train B → west @ 80 mph from Station B; distance = 280 mi; depart simultaneously.\n"
            "Find: (1) Time until meeting. (2) Distance from Station A.\n"
            "Show all steps with reasoning."
        ),
    },
    {
        "instruction": (
            "I have a really tricky algebra problem I've been stuck on for hours. "
            "A store is having a sale where everything is 25% off. After the "
            "discount, there is an additional 8% sales tax applied. If I paid "
            "$81.00 total for a jacket, what was the original price before any "
            "discount or tax? Please walk me through the solution step by step "
            "because I want to understand the process, not just get the answer. "
            "If you could also explain how to set up the equation that would be "
            "incredibly helpful. Thank you!"
        ),
        "output": (
            "Task: Find original price from discounted+taxed total.\n"
            "Given: 25% discount applied first; then 8% sales tax; final price = $81.00.\n"
            "Find: Original price before discount/tax.\n"
            "Setup equation and solve step-by-step."
        ),
    },
    {
        "instruction": (
            "Can you help me with this problem about compound interest? I want "
            "to invest $5,000 in a savings account that offers 4.5% annual "
            "interest compounded quarterly. How much money will I have after 10 "
            "years? Also, how much of that is interest earned versus the original "
            "principal? And what if the same rate was compounded monthly instead "
            "of quarterly – how much more would I earn? I'd appreciate it if you "
            "could show the formula and all the calculations clearly."
        ),
        "output": (
            "Task: Compound interest comparison.\n"
            "Given: P = $5,000; r = 4.5% annual; t = 10 years.\n"
            "Calculate:\n"
            "1. A(quarterly): n=4, show formula A = P(1 + r/n)^(nt).\n"
            "2. Interest earned = A − P.\n"
            "3. A(monthly): n=12, compare difference.\n"
            "Show all substitutions and arithmetic."
        ),
    },
    {
        "instruction": (
            "I'm having trouble with this geometry problem and I'd really "
            "appreciate some help. There's a rectangular garden that is 3 times "
            "as long as it is wide. A path that is 2 meters wide surrounds the "
            "garden on all sides. The total area including the path is 540 square "
            "meters. I need to find the dimensions of the garden itself (without "
            "the path). Can you set up the equation and solve it? Please explain "
            "each step clearly. Also tell me what the area of just the path is."
        ),
        "output": (
            "Task: Find garden dimensions from total area with surrounding path.\n"
            "Given: Garden length = 3 × width; path width = 2 m on all sides; total area (garden + path) = 540 m².\n"
            "Find: (1) Garden width w and length 3w. (2) Area of path only.\n"
            "Set up quadratic equation and solve step-by-step."
        ),
    },
    {
        "instruction": (
            "Hello, I'm studying for my statistics exam and I need help with "
            "probability. In a class of 30 students, 18 play basketball, 15 play "
            "soccer, and 10 play both basketball and soccer. If I pick a student "
            "at random, what is the probability that they play basketball or "
            "soccer? What is the probability they play neither sport? And what's "
            "the probability that they play exactly one sport? Please use proper "
            "notation and explain the inclusion-exclusion principle along the way. "
            "Thank you very much!"
        ),
        "output": (
            "Task: Probability with inclusion-exclusion.\n"
            "Given: n=30; |B|=18; |S|=15; |B∩S|=10.\n"
            "Find:\n"
            "1. P(B∪S) using inclusion-exclusion.\n"
            "2. P(neither) = 1 − P(B∪S).\n"
            "3. P(exactly one) = P(B∪S) − P(B∩S).\n"
            "Use proper set notation throughout."
        ),
    },
    {
        "instruction": (
            "I really need help with this calculus homework. I need to find the "
            "area between the curves y = x^2 and y = 4x - 3. First can you find "
            "the intersection points, then set up the definite integral, and "
            "finally compute the area? I'm also confused about which function is "
            "on top in the integration region. Please show every step of the "
            "integration and don't skip any algebra. If you could also sketch "
            "a rough description of what the region looks like that would help me "
            "visualize it."
        ),
        "output": (
            "Task: Area between curves.\n"
            "Curves: y = x² and y = 4x − 3.\n"
            "Steps:\n"
            "1. Find intersections: set x² = 4x − 3, solve quadratic.\n"
            "2. Determine which curve is upper in [x₁, x₂].\n"
            "3. Set up ∫(upper − lower) dx.\n"
            "4. Evaluate integral; show all algebra.\n"
            "5. Describe the bounded region."
        ),
    },
    {
        "instruction": (
            "Hey so I have this combinatorics problem I can't figure out. A "
            "committee of 5 people is to be formed from a group of 6 men and "
            "4 women. How many different committees can be formed if the committee "
            "must have at least 2 women? Please solve this by considering the "
            "different cases (exactly 2 women, exactly 3 women, exactly 4 women) "
            "and add them up. I want to see the combination calculations for each "
            "case separately. Also, is there a complementary counting approach?"
        ),
        "output": (
            "Task: Committee selection with gender constraint.\n"
            "Given: 6 men, 4 women; select committee of 5; require ≥ 2 women.\n"
            "Method 1 – Cases:\n"
            "• Exactly 2W: C(4,2)·C(6,3)\n"
            "• Exactly 3W: C(4,3)·C(6,2)\n"
            "• Exactly 4W: C(4,4)·C(6,1)\n"
            "Sum cases.\n"
            "Method 2 – Complement: C(10,5) − [C(4,0)·C(6,5) + C(4,1)·C(6,4)].\n"
            "Show all arithmetic."
        ),
    },
    {
        "instruction": (
            "I need help solving this system of equations for my linear algebra "
            "class. The system is: 2x + 3y - z = 1, x - y + 2z = 5, and "
            "3x + y + z = 8. Please solve this using both Gaussian elimination "
            "(showing the augmented matrix and all row operations) and Cramer's "
            "rule (computing all the determinants). I need both methods for my "
            "assignment. Thank you for your time and patience!"
        ),
        "output": (
            "Task: Solve 3×3 linear system by two methods.\n"
            "System: 2x + 3y − z = 1; x − y + 2z = 5; 3x + y + z = 8.\n"
            "Method 1: Gaussian elimination – augmented matrix, row ops → RREF.\n"
            "Method 2: Cramer's rule – compute D, Dx, Dy, Dz determinants.\n"
            "Show all steps for both."
        ),
    },
    {
        "instruction": (
            "Could you please help me with this number theory problem? I need to "
            "find the greatest common divisor of 252 and 198 using the Euclidean "
            "algorithm, then express the GCD as a linear combination of 252 and "
            "198 using the Extended Euclidean Algorithm. I also need to determine "
            "whether 252 and 198 are coprime and find the least common multiple. "
            "Please write out every division step clearly so I can follow along. "
            "I'm really struggling with the back-substitution part. Thanks!"
        ),
        "output": (
            "Task: GCD and LCM via Euclidean algorithm.\n"
            "Numbers: 252 and 198.\n"
            "Steps:\n"
            "1. Euclidean algorithm: show each division step → GCD.\n"
            "2. Extended Euclidean: back-substitute → GCD = 252a + 198b.\n"
            "3. Coprimality check.\n"
            "4. LCM = (252 × 198) / GCD.\n"
            "Show every step explicitly."
        ),
    },
    {
        "instruction": (
            "I'm preparing for a math competition and I need help with this "
            "optimization problem. A farmer has 600 meters of fencing and wants "
            "to enclose a rectangular field that borders a straight river. He "
            "doesn't need fencing along the river. What dimensions should the "
            "field have to maximize the enclosed area? Also, what is the maximum "
            "area? Can you solve this using calculus (taking derivatives) and also "
            "verify it using the AM-GM inequality? I want to see both approaches."
        ),
        "output": (
            "Task: Maximize rectangular area with one side along river.\n"
            "Given: 600 m fencing; 3 sides fenced (river = 4th side).\n"
            "Constraint: 2w + l = 600.\n"
            "Maximize: A = w × l.\n"
            "Method 1: Calculus – substitute, differentiate, find critical point.\n"
            "Method 2: AM-GM inequality verification.\n"
            "Find optimal w, l, and max area."
        ),
    },
    {
        "instruction": (
            "Hi! I'm working on a probability problem and I'm really confused. "
            "A bag contains 5 red balls, 3 blue balls, and 2 green balls. I draw "
            "3 balls without replacement. What is the probability of getting "
            "exactly 2 red balls and 1 blue ball? What is the probability of "
            "getting at least one green ball? What is the expected number of red "
            "balls drawn? Please show all the work using combinations and explain "
            "the hypergeometric distribution if that's relevant. I need to "
            "understand the concepts, not just the formulas."
        ),
        "output": (
            "Task: Probability calculations for drawing without replacement.\n"
            "Given: 5 red, 3 blue, 2 green balls; draw 3 without replacement.\n"
            "Find:\n"
            "1. P(exactly 2R, 1B) = C(5,2)·C(3,1)/C(10,3).\n"
            "2. P(≥1G) = 1 − P(0G) = 1 − C(8,3)/C(10,3).\n"
            "3. E[red drawn] using hypergeometric mean = n·K/N.\n"
            "Explain hypergeometric distribution connection."
        ),
    },
    {
        "instruction": (
            "Can you help me understand and solve this sequences and series "
            "problem? Find the sum of the first 20 terms of the arithmetic "
            "sequence where the first term is 7 and the common difference is 3. "
            "Then find the sum of the first 10 terms of the geometric series "
            "where the first term is 2 and the common ratio is 3. Also, does the "
            "geometric series 1 + 1/2 + 1/4 + 1/8 + ... converge? If so, what "
            "is its sum? Please show the formulas and all substitutions."
        ),
        "output": (
            "Task: Arithmetic & geometric series calculations.\n"
            "1. Arithmetic: a₁=7, d=3, n=20 → S₂₀ = n/2·(2a₁ + (n-1)d). Compute.\n"
            "2. Geometric: a₁=2, r=3, n=10 → S₁₀ = a₁(rⁿ−1)/(r−1). Compute.\n"
            "3. Infinite geometric: a=1, r=1/2 → |r|<1, converges → S∞ = a/(1−r). Compute.\n"
            "Show all substitutions and final answers."
        ),
    },
    # ── Logical Reasoning ───────────────────────────────────────────────
    {
        "instruction": (
            "I have a logic puzzle I'd like you to solve. There are five houses "
            "in a row, each painted a different color. In each house lives a "
            "person of a different nationality who drinks a different beverage, "
            "smokes a different brand, and keeps a different pet. Here are the "
            "clues: 1) The Brit lives in the red house. 2) The Swede keeps dogs. "
            "3) The Dane drinks tea. 4) The green house is just to the left of the "
            "white house. 5) The green house owner drinks coffee. 6) The person "
            "who smokes Pall Mall keeps birds. 7) The owner of the yellow house "
            "smokes Dunhill. 8) The person in the center house drinks milk. "
            "9) The Norwegian lives in the first house. 10) The person who smokes "
            "Blend lives next to the person who keeps cats. Please solve this "
            "systematically and state who owns the fish."
        ),
        "output": (
            "Task: Solve Einstein's riddle / Zebra puzzle.\n"
            "Setup: 5 houses in row; attributes: color, nationality, beverage, cigarette, pet.\n"
            "Clues:\n"
            "1) Brit→red 2) Swede→dogs 3) Dane→tea 4) green left-of white 5) green→coffee\n"
            "6) Pall Mall→birds 7) yellow→Dunhill 8) center→milk 9) Norwegian→house 1\n"
            "10) Blend neighbor→cats.\n"
            "Solve systematically; identify fish owner."
        ),
    },
    {
        "instruction": (
            "I need some help with a logic problem from my discrete mathematics "
            "course. We have the following premises: (1) If it rains, then the "
            "ground is wet. (2) If the ground is wet, then the game is cancelled. "
            "(3) The game was not cancelled. Using these premises, I need to "
            "prove that it did not rain, using formal logical rules like modus "
            "ponens, modus tollens, hypothetical syllogism, etc. Please write "
            "out the formal proof with each step justified by the rule used. "
            "Also, is the argument valid? Can you show the truth table too?"
        ),
        "output": (
            "Task: Formal proof in propositional logic.\n"
            "Let R = rains, W = ground wet, C = game cancelled.\n"
            "Premises: (1) R → W; (2) W → C; (3) ¬C.\n"
            "Prove: ¬R.\n"
            "Write step-by-step proof citing rules (modus tollens, hypothetical syllogism).\n"
            "Also: show truth table → confirm validity."
        ),
    },
    # ── General Knowledge / QA ──────────────────────────────────────────
    {
        "instruction": (
            "Hey, I've been reading about renewable energy and I'm really "
            "curious about the differences between solar and wind energy. Could "
            "you explain how each one works in simple terms? What are the main "
            "advantages and disadvantages of each? I'd also like to know about "
            "the cost comparisons, efficiency rates, and environmental impact. "
            "Which one is better for residential use versus large-scale power "
            "plants? If you could give some real-world statistics or examples "
            "that would be really helpful. Thank you!"
        ),
        "output": (
            "Task: Compare solar vs wind energy.\n"
            "Cover:\n"
            "1. How each works (simplified).\n"
            "2. Pros/cons of each.\n"
            "3. Cost, efficiency, environmental impact comparison.\n"
            "4. Best use: residential vs utility-scale.\n"
            "Include real statistics/examples."
        ),
    },
    {
        "instruction": (
            "I'm writing an essay about the causes of World War I and I need help "
            "organizing my thoughts. Can you explain the main causes including "
            "the alliance system, militarism, imperialism, and nationalism? Also "
            "how did the assassination of Archduke Franz Ferdinand trigger the "
            "war? I want to understand the chain of events from June 28, 1914 "
            "to the declarations of war in August 1914. Were there any attempts "
            "to prevent the war? What role did the arms race between Britain and "
            "Germany play? Please be detailed but organized."
        ),
        "output": (
            "Task: Analyze causes of WWI for essay.\n"
            "Structure:\n"
            "1. Long-term causes: alliance system, militarism, imperialism, nationalism.\n"
            "2. Arms race: Britain vs Germany (naval focus).\n"
            "3. Trigger: assassination of Archduke Franz Ferdinand, June 28, 1914.\n"
            "4. Chain of events: June 28 → August 1914 declarations.\n"
            "5. Diplomatic failure / prevention attempts.\n"
            "Detailed but organized."
        ),
    },
    {
        "instruction": (
            "Can you explain how the human immune system works? I'm specifically "
            "interested in the difference between innate and adaptive immunity. "
            "What are the roles of white blood cells, antibodies, and T cells? "
            "How do vaccines take advantage of the immune system's memory? I'm a "
            "biology student so you can use proper terminology, but please define "
            "any really technical terms. Also, can you explain what happens when "
            "the immune system malfunctions – like in autoimmune diseases or "
            "immunodeficiency? Thank you so much for the detailed explanation!"
        ),
        "output": (
            "Task: Explain human immune system (biology level).\n"
            "Cover:\n"
            "1. Innate vs adaptive immunity – mechanisms, timing.\n"
            "2. Key players: WBCs, antibodies, T-cells (helper, killer, memory).\n"
            "3. Vaccine mechanism → immune memory.\n"
            "4. Malfunctions: autoimmune diseases, immunodeficiency.\n"
            "Use proper terminology; define technical terms."
        ),
    },
    {
        "instruction": (
            "I'd really like to understand the basics of quantum computing. I'm "
            "a computer science student and I keep hearing about qubits, "
            "superposition, and entanglement, but I don't really get it. Can you "
            "explain how quantum computers differ from classical computers? What "
            "are the key quantum properties that make quantum computation "
            "powerful? Give me examples of problems where quantum computers "
            "would be much faster, like Shor's algorithm for factoring and "
            "Grover's algorithm for search. Also, what are the current "
            "limitations? I don't need super deep physics, just a solid "
            "conceptual understanding."
        ),
        "output": (
            "Task: Explain quantum computing fundamentals (CS student level).\n"
            "Cover:\n"
            "1. Classical vs quantum: bits vs qubits.\n"
            "2. Key properties: superposition, entanglement, interference.\n"
            "3. Quantum advantage examples: Shor's algorithm (factoring), Grover's (search).\n"
            "4. Current limitations (decoherence, error rates, qubit count).\n"
            "Conceptual depth, minimal physics."
        ),
    },
    {
        "instruction": (
            "I need help understanding the greenhouse effect and climate change "
            "for my environmental science class. Can you explain the natural "
            "greenhouse effect and how it keeps Earth warm? Then explain how "
            "human activities – especially burning fossil fuels, deforestation, "
            "and agriculture – have enhanced the greenhouse effect. What are the "
            "main greenhouse gases and their relative contributions? I'd like "
            "to understand the difference between the greenhouse effect and "
            "global warming. What are the predicted consequences if we don't "
            "reduce emissions – sea level rise, extreme weather, biodiversity "
            "loss, etc.? What are some proposed solutions?"
        ),
        "output": (
            "Task: Explain greenhouse effect & climate change (env science level).\n"
            "Structure:\n"
            "1. Natural greenhouse effect → Earth's temperature regulation.\n"
            "2. Enhanced greenhouse: fossil fuels, deforestation, agriculture.\n"
            "3. Main GHGs: CO₂, CH₄, N₂O, F-gases – relative contributions.\n"
            "4. Greenhouse effect vs global warming distinction.\n"
            "5. Predicted consequences: sea level, weather, biodiversity.\n"
            "6. Proposed solutions."
        ),
    },
    {
        "instruction": (
            "I have a philosophy question. Can you explain the trolley problem "
            "and the different ethical frameworks that people use to analyze it? "
            "Specifically, I'd like to understand utilitarianism versus "
            "deontological ethics and how each would approach the trolley "
            "problem differently. What about virtue ethics? And what's the "
            "difference between the standard trolley problem and the fat man "
            "variant? Why do most people answer differently for each version "
            "even though the utilitarian calculus is the same? I'm writing a "
            "paper on this so detailed philosophical analysis would be great."
        ),
        "output": (
            "Task: Analyze trolley problem through ethical frameworks.\n"
            "Cover:\n"
            "1. Standard trolley problem → utilitarian response (maximize lives).\n"
            "2. Deontological perspective (Kant – means vs ends).\n"
            "3. Virtue ethics approach.\n"
            "4. Fat man variant – why responses differ despite same utilitarian calculus.\n"
            "5. Psychological explanation for inconsistency.\n"
            "Depth: philosophical analysis for paper."
        ),
    },
    # ── Summarization / Condensation ────────────────────────────────────
    {
        "instruction": (
            "Can you please read the following passage and give me a concise "
            "summary? Here is the text: The theory of plate tectonics describes "
            "the large-scale motion of seven large plates and the movements of a "
            "larger number of smaller plates of Earth's lithosphere. The model "
            "builds on the concept of continental drift, a theory first proposed "
            "by Alfred Wegener in 1912. The geoscientific community accepted "
            "plate-tectonic theory after seafloor spreading was validated in the "
            "mid-1960s. The lithosphere, the rigid outermost shell of the planet, "
            "is broken into tectonic plates. These plates rest on top of the "
            "asthenosphere, a more plastic layer of the upper mantle. The plates "
            "move relative to each other at speeds ranging from 0 to 100 mm "
            "annually. Plate boundaries are commonly associated with geological "
            "events such as earthquakes and the creation of topographic features. "
            "Most of the world's active volcanoes occur along plate boundaries."
        ),
        "output": (
            "Task: Summarize plate tectonics passage.\n"
            "Key points: 7 major + smaller plates in lithosphere; built on Wegener's 1912 continental drift; accepted post-1960s seafloor spreading validation; plates rest on asthenosphere; move 0–100 mm/yr; boundaries → earthquakes, volcanoes, topographic features."
        ),
    },
    {
        "instruction": (
            "I have a really long email thread about a project deadline and I "
            "need to write a brief summary for my manager. Basically the client "
            "originally wanted the deliverable by March 15th but then on February "
            "20th they changed the scope to include an additional analytics "
            "module. Our lead developer estimated an extra 3 weeks of work, "
            "meaning a new target of April 5th. The project manager negotiated "
            "with the client and they agreed to April 1st as a compromise, but "
            "only if we deliver a preliminary version of the analytics dashboard "
            "by March 22nd. The client is also requesting weekly status reports "
            "starting immediately. Can you summarize this into 2-3 sentences for "
            "my manager?"
        ),
        "output": (
            "Task: Summarize project timeline email for manager (2-3 sentences).\n"
            "Facts: Original deadline March 15 → scope change Feb 20 (added analytics module) → dev estimate +3 weeks → negotiated new deadline April 1 → condition: preliminary analytics dashboard by March 22 → client requires weekly status reports effective immediately."
        ),
    },
    # ── Mixed Domain (Science/Economics/Law) ────────────────────────────
    {
        "instruction": (
            "I'm trying to understand supply and demand in economics. Can you "
            "explain the law of demand and the law of supply? What determines "
            "the equilibrium price and quantity? How do shifts in supply or "
            "demand curves affect equilibrium? I'd also like you to explain "
            "price elasticity of demand – what it means, how to calculate it, "
            "and what makes a good elastic versus inelastic. Can you give "
            "examples of elastic and inelastic goods? Finally, what happens "
            "when the government imposes a price ceiling or price floor? "
            "Please explain with diagrams described in words if possible."
        ),
        "output": (
            "Task: Explain supply & demand fundamentals.\n"
            "Cover:\n"
            "1. Law of demand; law of supply.\n"
            "2. Equilibrium price/quantity determination.\n"
            "3. Curve shifts → equilibrium changes.\n"
            "4. Price elasticity of demand: definition, formula, elastic vs inelastic + examples.\n"
            "5. Price ceiling / price floor effects.\n"
            "Describe diagrams verbally."
        ),
    },
    {
        "instruction": (
            "I'm a pre-law student and I need help understanding the difference "
            "between civil law and criminal law. Can you explain the key "
            "distinctions in terms of burden of proof, types of cases, penalties, "
            "and who initiates the case? I'd also like to understand the "
            "difference between common law and statutory law. What is the role "
            "of precedent in common law systems? Can you give examples of "
            "landmark cases that established important legal precedents? "
            "Finally, how does the appeals process work? Please be thorough "
            "but accessible."
        ),
        "output": (
            "Task: Compare legal concepts for pre-law student.\n"
            "Cover:\n"
            "1. Civil vs criminal law: burden of proof, case types, penalties, initiating party.\n"
            "2. Common law vs statutory law.\n"
            "3. Role of precedent (stare decisis) in common law.\n"
            "4. Landmark precedent examples.\n"
            "5. Appeals process.\n"
            "Thorough but accessible."
        ),
    },
    {
        "instruction": (
            "I have a physics problem about projectile motion. A ball is thrown "
            "from the top of a building that is 45 meters tall with an initial "
            "horizontal velocity of 20 meters per second. Ignoring air resistance "
            "and using g = 9.8 m/s^2, I need to find: (1) how long it takes for "
            "the ball to hit the ground, (2) how far from the base of the "
            "building it lands, (3) the velocity of the ball just before it hits "
            "the ground (both magnitude and direction). Please decompose the "
            "motion into horizontal and vertical components and solve each part "
            "step by step."
        ),
        "output": (
            "Task: Solve projectile motion problem.\n"
            "Given: Height = 45 m; v₀ₓ = 20 m/s; v₀ᵧ = 0; g = 9.8 m/s²; no air resistance.\n"
            "Find:\n"
            "1. Time to ground: 45 = ½·g·t².\n"
            "2. Horizontal range: x = v₀ₓ·t.\n"
            "3. Final velocity: magnitude √(vₓ² + vᵧ²) and angle θ = arctan(vᵧ/vₓ).\n"
            "Decompose into horizontal/vertical; solve step-by-step."
        ),
    },
    {
        "instruction": (
            "Help me solve this chemistry stoichiometry problem. When 25.0 grams "
            "of iron (Fe) reacts with excess oxygen gas (O2), iron(III) oxide "
            "(Fe2O3) is formed. The balanced equation is 4Fe + 3O2 → 2Fe2O3. "
            "Calculate: (a) how many moles of Fe2O3 are produced, (b) how many "
            "grams of Fe2O3 are produced, and (c) how many grams of O2 are "
            "consumed. The molar masses are Fe = 55.845 g/mol, O = 16.00 g/mol, "
            "Fe2O3 = 159.69 g/mol. Show all dimensional analysis and mole "
            "ratios clearly."
        ),
        "output": (
            "Task: Stoichiometry calculation.\n"
            "Reaction: 4Fe + 3O₂ → 2Fe₂O₃.\n"
            "Given: 25.0 g Fe; excess O₂; M(Fe)=55.845, M(O)=16.00, M(Fe₂O₃)=159.69 g/mol.\n"
            "Find:\n"
            "(a) mol Fe₂O₃ produced (mole ratio 4Fe:2Fe₂O₃).\n"
            "(b) grams Fe₂O₃ produced.\n"
            "(c) grams O₂ consumed (mole ratio 4Fe:3O₂).\n"
            "Show dimensional analysis."
        ),
    },
    {
        "instruction": (
            "I need to understand the water cycle for my earth science class. "
            "Can you explain each stage – evaporation, condensation, "
            "precipitation, collection, and transpiration? How does solar energy "
            "drive the cycle? What role do oceans play versus freshwater sources? "
            "I'd also like to know how human activities like deforestation, "
            "urbanization, and pollution affect the water cycle. Can you include "
            "some statistics about how much water is in each reservoir (oceans, "
            "ice caps, groundwater, fresh surface water)? Thank you."
        ),
        "output": (
            "Task: Explain water cycle (earth science level).\n"
            "Cover:\n"
            "1. Stages: evaporation, condensation, precipitation, collection, transpiration.\n"
            "2. Solar energy as driver.\n"
            "3. Oceans vs freshwater role.\n"
            "4. Human impacts: deforestation, urbanization, pollution.\n"
            "5. Water reservoir stats: oceans, ice caps, groundwater, surface.\n"
            "Include statistics."
        ),
    },
    # ── Math with Code ──────────────────────────────────────────────────
    {
        "instruction": (
            "I need a Python function to solve the knapsack problem using dynamic "
            "programming. The inputs are a list of items where each item has a "
            "weight and a value, and a maximum capacity W. For example, items = "
            "[(2, 3), (3, 4), (4, 5), (5, 6)] and W = 8. The function should "
            "return the maximum value achievable and the list of items selected. "
            "Please explain the DP table construction and the backtracking to "
            "find selected items. Time complexity should be O(nW) and space "
            "O(nW). Include test cases."
        ),
        "output": (
            "Task: 0/1 Knapsack – DP solution in Python.\n"
            "Input: items = [(weight, value), ...]; capacity W.\n"
            "Example: items=[(2,3),(3,4),(4,5),(5,6)], W=8.\n"
            "Output: (max_value, selected_items).\n"
            "Requirements: DP table construction + backtracking; O(nW) time/space.\n"
            "Include explanation and test cases."
        ),
    },
    {
        "instruction": (
            "I'm working on a machine learning project and I need to implement "
            "gradient descent from scratch in Python to minimize a simple "
            "quadratic function f(x) = 3x^2 - 12x + 7. Can you write the code "
            "that starts from an initial guess x0 = 0, uses a learning rate of "
            "0.1, and runs for 100 iterations? I want to see x converge to the "
            "minimum. Also compute the derivative analytically (f'(x) = 6x - 12) "
            "and show me a plot of how x changes over iterations. Please also "
            "explain what happens if the learning rate is too high or too low."
        ),
        "output": (
            "Task: Implement gradient descent in Python for f(x) = 3x² − 12x + 7.\n"
            "Params: x₀=0; lr=0.1; iterations=100.\n"
            "Derivative: f'(x) = 6x − 12.\n"
            "Output: convergence trace + plot of x vs iteration.\n"
            "Discuss lr sensitivity (too high → diverge, too low → slow)."
        ),
    },
]
