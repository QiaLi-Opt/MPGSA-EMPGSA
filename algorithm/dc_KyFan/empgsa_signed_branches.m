function [branchRows, branchSigns, branchGaps] = empgsa_signed_branches(X,K,mu,eta,G)
% Enumerate every near-active group, using one representative for the zero rows.

zeroRows = all(X == 0, 2);
values = X(:);
numEntries = numel(values);
validateattributes(K, {'numeric'}, {'scalar','integer','>=',1,'<=',numEntries});
validateattributes(mu, {'numeric'}, {'scalar','real','finite','nonnegative'});
validateattributes(eta, {'numeric'}, {'scalar','real','finite','positive'});

if mu == 0
    % The penalty has only one distinct linear branch: the zero function.
    branchRows = zeros(1,0);
    branchSigns = zeros(1,0);
    branchGaps = 0;
    return;
end

numCoupled = numEntries;
if any(zeroRows)
    freeEntries = repmat(zeroRows, 1, size(X,2));
    coupled = find(~freeEntries(:));
    free = find(freeEntries(:));
    [~, order] = sort(abs(values(coupled)), 'descend');
    [~, freeOrder] = sort(abs(G(free)), 'descend');
    free = free(freeOrder);
    positions = [coupled(order); free];
    magnitudes = abs(values(positions));
    numCoupled = numel(coupled);
    freeSigns = -sign(G(free));
    freeSigns(freeSigns == 0) = 1;
else
    [magnitudes, positions] = sort(abs(values), 'descend');
end
alignedSigns = ones(numEntries,1);
alignedSigns(values(positions) < 0) = -1;

branchRows = zeros(0,K);
branchSigns = zeros(0,K);
branchGaps = zeros(0,1);
chosenRanks = zeros(1,K);
chosenSigns = zeros(1,K);
nextRank = ones(1,K);
tryAligned = true(1,K);
prefixGap = zeros(1,K);
depth = 1;

while depth > 0
    rank = nextRank(depth);
    if rank > numEntries - (K-depth)
        depth = depth - 1;
        continue;
    end

    % At slot depth, rank >= depth, so every contribution is nonnegative.
    alignedGap = prefixGap(depth) + mu * (magnitudes(depth) - magnitudes(rank));
    if alignedGap >= eta
        % Later ranks have no larger magnitude, even with their best sign.
        depth = depth - 1;
        continue;
    end

    if rank > numCoupled
        % The coupled prefix fixes both the branch gap and the constrained part.
        % Fill every remaining slot from the gradient-ranked zero entries.
        gap = alignedGap;
        for slot = depth+1:K
            gap = gap + mu * magnitudes(slot);
        end
        if gap < eta
            freeSlots = 1:(K-depth+1);
            prefix = reshape(positions(chosenRanks(1:depth-1)),1,[]);
            branchRows(end+1,:) = [prefix, reshape(free(freeSlots),1,[])];
            branchSigns(end+1,:) = [chosenSigns(1:depth-1), reshape(freeSigns(freeSlots),1,[])];
            branchGaps(end+1,1) = gap;
        end
        depth = depth - 1;
        continue;
    end

    branchSign = alignedSigns(rank);
    if tryAligned(depth)
        gap = alignedGap;
        tryAligned(depth) = false;
    else
        gap = alignedGap + 2 * mu * magnitudes(rank);
        branchSign = -branchSign;
        nextRank(depth) = rank + 1;
        tryAligned(depth) = true;
        if gap >= eta
            continue;
        end
    end

    chosenRanks(depth) = rank;
    chosenSigns(depth) = branchSign;
    if depth == K
        branchRows(end+1,:) = positions(chosenRanks);
        branchSigns(end+1,:) = chosenSigns;
        branchGaps(end+1,1) = gap;
    else
        depth = depth + 1;
        nextRank(depth) = rank + 1;
        tryAligned(depth) = true;
        prefixGap(depth) = gap;
    end
end
end
