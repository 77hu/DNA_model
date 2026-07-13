
import os

def read_fasta(fasta_path):
    print(f"Reading FASTA from {fasta_path}...")
    genome = {}
    current_chrom = None
    seq_parts = []
    
    with open(fasta_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if current_chrom:
                    genome[current_chrom] = "".join(seq_parts)
                current_chrom = line[1:].split()[0] # Take first word as ID
                seq_parts = []
            else:
                seq_parts.append(line)
        if current_chrom:
            genome[current_chrom] = "".join(seq_parts)
            
    print(f"Loaded {len(genome)} sequences.")
    return genome

def reverse_complement(seq):
    compl_map = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")
    return seq.translate(compl_map)[::-1]

def extract_genes(gff_path, genome_path, output_path):
    genome = read_fasta(genome_path)

    print(f"Parsing GFF from {gff_path}...")
    genes = []
    with open(gff_path, 'r') as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.strip().split('\t')
            if len(parts) < 9:
                continue
            
            feat_type = parts[2]
            if feat_type == 'gene':
                attributes = parts[8]
                attr_dict = dict(item.split('=') for item in attributes.split(';') if '=' in item)
                gene_id = attr_dict.get('ID')
                
                if gene_id:
                    genes.append({
                        'chrom': parts[0],
                        'start': int(parts[3]),
                        'end': int(parts[4]),
                        'strand': parts[6],
                        'id': gene_id
                    })
    
    print(f"Found {len(genes)} genes.")
    
    sequences = []
    TSS_UP = 500
    TSS_DOWN = 2000
    TTS_UP = 2000 
    TTS_DOWN = 500
    
    skip_count = 0
    with open(output_path, 'w') as out_f:
        for g in genes:
            chrom_id = g['chrom']
            if chrom_id not in genome:
                skip_count += 1
                continue
                
            chrom_seq = genome[chrom_id]
            chrom_len = len(chrom_seq)
            
            gene_start = g['start'] - 1
            gene_end = g['end']
            
            try:
                if g['strand'] == '+':
                    p1_start = gene_start - TSS_UP
                    p1_end = gene_start + TSS_DOWN
                    
                    p2_start = gene_end - TTS_UP
                    p2_end = gene_end + TTS_DOWN
                    
                    if p1_start < 0 or p2_end > chrom_len:
                        skip_count += 1
                        continue
                        
                    seq1 = chrom_seq[p1_start:p1_end]
                    seq2 = chrom_seq[p2_start:p2_end]
                    
                    full_seq = seq1 + seq2
                    
                else: # Strand '-'
                    # TSS is End. Upstream 500 -> [End, End+500] (Ref)
                    # Downstream 2000 -> [End-2000, End] (Ref)
                    # Ref Range: [End-2000, End+500]
                    p1_start = gene_end - TSS_DOWN
                    p1_end = gene_end + TSS_UP
                    
                    # TTS is Start. Upstream 2000 -> [Start, Start+2000] (Ref)
                    # Downstream 500 -> [Start-500, Start] (Ref)
                    # Ref Range: [Start-500, Start+2000]
                    p2_start = gene_start - TTS_DOWN
                    p2_end = gene_start + TTS_UP
                    
                    if p2_start < 0 or p1_end > chrom_len:
                        skip_count += 1
                        continue
                    
                    # Extract from Reference
                    raw_seq1 = chrom_seq[p1_start:p1_end] # TSS region on ref
                    raw_seq2 = chrom_seq[p2_start:p2_end] # TTS region on ref
                    
                    # Reverse Complement to get actual gene strand sequence
                    # AND ensure 5' -> 3' order
                    
                    # raw_seq1 is [End-2000 ... End+500]
                    # RC of raw_seq1 becomes [End+500 (TSS-500) ... End ... End-2000 (TSS+2000)]
                    seq1 = reverse_complement(raw_seq1)
                    
                    # raw_seq2 is [Start-500 ... Start+2000]
                    # RC of raw_seq2 becomes [Start+2000 (TTS-2000) ... Start ... Start-500 (TTS+500)]
                    seq2 = reverse_complement(raw_seq2)
                    
                    # Concatenate TSS part + TTS part
                    full_seq = seq1 + seq2
                
                if len(full_seq) != 5000:
                    continue
                    
                out_f.write(f">{g['id']}\n{full_seq}\n")
                
            except Exception as e:
                skip_count += 1

    print(f"Extraction complete. Skipped {skip_count} genes.")

if __name__ == "__main__":
    extract_genes(
        r"TAIR10_GFF3_genes.gff",
        r"TAIR10_chr_all.fas",
        r"pretrain_genes_5k.fas"
    )
