import ssl
import nltk

def download_all():
    print("Configuring SSL context bypass for NLTK downloads...")
    # Bypass SSL verification for downloads (fixes corporate proxy / custom cert issues)
    try:
        ssl._create_default_https_context = ssl._create_unverified_context
        print("SSL context bypassed.")
    except AttributeError:
        print("Could not bypass SSL context (AttributeError), continuing anyway...")
        
    packages = [
        'punkt',
        'stopwords',
        'averaged_perceptron_tagger',
        'brown',
        'wordnet'
    ]
    
    print("\nStarting download of linguistic resources...")
    for pkg in packages:
        try:
            print(f"Downloading '{pkg}'...")
            nltk.download(pkg, quiet=False, raise_on_error=True)
            print(f"Successfully downloaded '{pkg}'")
        except Exception as e:
            print(f"Error downloading '{pkg}': {e}")
            
    print("\nResource download verification complete.")

if __name__ == '__main__':
    download_all()
