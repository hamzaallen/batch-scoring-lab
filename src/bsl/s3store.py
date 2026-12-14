"""S3 locations as s3://bucket/prefix, and one S3 client per process.

On EKS the client finds its credentials by itself: EKS Pod Identity gives the pod a URL and a
token file (AWS_CONTAINER_CREDENTIALS_FULL_URI, AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE), and boto3
asks the node's Pod Identity agent for short-lived credentials, renewed before they expire.
No keys anywhere: not in the image, the chart, or a Secret.
"""
import functools


def is_s3(location):
    return str(location).startswith("s3://")


def split(url):
    """s3://bucket/some/prefix -> ("bucket", "some/prefix"); the prefix may be empty."""
    if not is_s3(url):
        raise ValueError(f"not an S3 location: {url!r}")
    bucket, _, prefix = url[len("s3://"):].partition("/")
    if not bucket:
        raise ValueError(f"no bucket in {url!r}")
    return bucket, prefix.strip("/")


def key(prefix, *parts):
    """Join key parts with single slashes, skipping empty ones."""
    return "/".join(p.strip("/") for p in (prefix, *parts) if p and p.strip("/"))


@functools.cache
def client():
    import boto3                     # only where S3 is used: the GitHub and folder paths never load it
    return boto3.client("s3")
